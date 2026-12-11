"""Core gridscan engine: crash-safe page store, sessions, scanning, inspect."""

import threading
import weakref

from . import _format as F


def _validate_axis(axis):
    if not isinstance(axis, str) or axis not in F.AXES:
        raise ValueError("axis must be the string 'H' or 'V'")
    return F.AXES.index(axis)


def _validate_n(n):
    if isinstance(n, bool) or not isinstance(n, int) or not (0 <= n < F.GRID):
        raise ValueError("line number n must be an int in 0..1023")
    return n


def _validate_data(data):
    if not isinstance(data, bytes) or len(data) != F.PAGE_SIZE:
        raise ValueError(
            "a scan takes exactly 1024 bytes (a single 1024-byte bytes line)"
        )


def _zero_line():
    return bytes(F.PAGE_SIZE)


class _LineIndexState:
    """In-memory mirror of one logical double-buffered line-index page."""

    __slots__ = ("active", "seq", "entries")

    def __init__(self):
        self.active = None       # physical page of the current slot
        self.seq = 0
        self.entries = [(0, 0)] * F.LINE_ENTRIES_PER_PAGE


class Session:
    """One open work card. Threads of the same acquisition process share it."""

    def __init__(self, card):
        self._card = card
        self._lock = threading.RLock()
        self._recover()

    # ------------------------------------------------------------- recovery
    def _recover(self):
        card = self._card

        # Double-buffered commit page: higher valid sequence wins.
        commit_candidates = []
        for page_no in range(F.COMMIT_PAGES):
            parsed = F.parse_commit_page(card.read(page_no))
            if parsed is not None:
                commit_candidates.append((page_no, parsed))
        if commit_candidates:
            page_no, (seq, version, free_page) = max(
                commit_candidates, key=lambda item: item[1][0])
            self._commit_active = page_no
            self._commit_seq = seq
            self._version = version
            self._free = max(F.DATA_BASE, free_page)
        else:
            # An all-zero card: edition 0, nothing signed yet.
            self._commit_active = None
            self._commit_seq = 0
            self._version = 0
            self._free = F.DATA_BASE

        # Two independent double-buffered line-index regions (H and V), so a
        # horizontal and a vertical line can never share an entry slot.
        self._line_idx = [
            [_LineIndexState() for _ in range(F.N_LINE_IDX_PER_AXIS)]
            for _ in F.AXES]
        for offset in range(F.LINE_INDEX_PAGES):
            physical = F.LINE_INDEX_BASE + offset
            parsed = F.parse_line_index_page(card.read(physical))
            if parsed is None:
                continue
            kind, seq, logical, entries = parsed
            axis_index = 0 if kind == F.KIND_H else 1
            state = self._line_idx[axis_index][logical]
            if seq > state.seq:
                state.seq = seq
                state.active = physical
                state.entries = list(entries)

        flat_lines = []  # (line_version, data_page, axis_index, n)
        referenced = []
        for axis_index in range(len(F.AXES)):
            for logical, state in enumerate(self._line_idx[axis_index]):
                for slot, (line_version, data_page) in enumerate(
                        state.entries):
                    if line_version and data_page:
                        n = logical * F.LINE_ENTRIES_PER_PAGE + slot
                        flat_lines.append(
                            (line_version, data_page, axis_index, n))
                        referenced.append(data_page)

        # A scan whose line index landed but whose commit did not is the one
        # unacknowledged scan. Reopen rolls it forward as a whole, so it can
        # never be half-visible; otherwise it is wholly absent.
        dangling = {item[0] for item in flat_lines
                    if item[0] > self._version}
        if dangling:
            if dangling != {self._version + 1}:
                raise ValueError("corrupt work card: unrecoverable editions")
            self._version += 1
            self._commit_seq += 1
            target = self._other_commit_slot()
            card.write(target, F.build_commit_page(
                self._commit_seq, self._version, self._free))
            self._commit_active = target

        if referenced:
            self._free = max(self._free, max(referenced) + 1)

        # Rebuild the full materialized plate from committed line history.
        # This is the reopen-time repair for any torn single-buffered block
        # page left by a hard stop; it is not part of any per-scan budget.
        self._grid = bytearray(F.GRID * F.GRID)
        self._line_versions = [[0] * F.GRID for _ in F.AXES]
        flat_lines.sort(key=lambda item: (item[0], item[2], item[3]))
        for line_version, data_page, axis_index, n in flat_lines:
            if not (1 <= line_version <= self._version):
                continue
            data = card.read(data_page)
            if len(data) != F.PAGE_SIZE:
                raise ValueError("corrupt work card: bad data page")
            self._line_versions[axis_index][n] = line_version
            self._apply_to_grid(axis_index, n, data)

        # Re-materialize every block page from the rebuilt plate so the card
        # is internally consistent again and independent heads read exact data.
        self._block_seq = self._commit_seq
        self._rewrite_all_block_pages()

    def _rewrite_all_block_pages(self):
        for block_index in range(F.N_BLOCKS):
            for chunk in range(F.N_CHUNKS):
                self._write_block_page(block_index, chunk)

    def _other_commit_slot(self):
        if self._commit_active is None:
            return 0
        return 1 - self._commit_active

    def _rewrite_line_index(self, axis_index, logical):
        state = self._line_idx[axis_index][logical]
        state.seq += 1
        kind = F.KIND_H if axis_index == 0 else F.KIND_V
        slot0 = F.line_index_physical(axis_index, logical, 0)
        target = slot0 if state.active is None else slot0 + (
            1 if state.active == slot0 else 0)
        self._card.write(target, F.build_line_index_page(
            kind, state.seq, logical, state.entries))
        state.active = target

    def _write_block_page(self, block_index, chunk):
        """Materialize one block page (a ROWS_PER_BLOCK x COLS_PER_CHUNK tile)
        from the in-memory plate. The last block may hold fewer rows; unused
        payload cells stay zero."""
        self._block_seq += 1
        top = block_index * F.ROWS_PER_BLOCK
        left = chunk * F.COLS_PER_CHUNK
        rows_in_block = min(F.ROWS_PER_BLOCK, F.GRID - top)
        payload = bytearray(F.BLOCK_PAYLOAD)
        for r in range(rows_in_block):
            row = top + r
            base = row * F.GRID + left
            payload[r * F.COLS_PER_CHUNK:
                    (r + 1) * F.COLS_PER_CHUNK] = self._grid[
                base:base + F.COLS_PER_CHUNK]
        self._card.write(
            F.block_physical(block_index, chunk),
            F.build_block_page(self._block_seq, block_index, chunk,
                               bytes(payload)))

    def _apply_to_grid(self, axis_index, n, data):
        if axis_index == 0:  # H: data ordered by ascending column
            base = n * F.GRID
            self._grid[base:base + F.GRID] = data
        else:  # V: data ordered by ascending row
            for row, value in enumerate(data):
                self._grid[row * F.GRID + n] = value

    # ------------------------------------------------------------- signing
    def scan(self, axis, n, data):
        axis_index = _validate_axis(axis)
        n = _validate_n(n)
        _validate_data(data)
        card = self._card
        with self._lock:
            new_version = self._version + 1
            data_page = self._free

            # 1) append-only signed line page; a torn, never-indexed page is
            #    harmless because nothing references it until the commit.
            card.write(data_page, data)
            self._free += 1

            # 2) apply to the plate, then materialize exactly the affected
            #    block pages. A V line touches one page per block; an H line
            #    touches every chunk of its single block. Both are <= 32.
            self._apply_to_grid(axis_index, n, data)
            if axis_index == 1:
                for block_index in range(F.N_BLOCKS):
                    chunk = n // F.COLS_PER_CHUNK
                    self._write_block_page(block_index, chunk)
            else:
                block_index = n // F.ROWS_PER_BLOCK
                for chunk in range(F.N_CHUNKS):
                    self._write_block_page(block_index, chunk)

            # 3) double-buffered line-index entry for this exact line.
            logical, slot = F.line_location(axis_index, n)
            self._line_idx[axis_index][logical].entries[slot] = (
                new_version, data_page)
            self._rewrite_line_index(axis_index, logical)

            # 4) commit publishes the edition atomically. Before this write
            # the scan is absent from every committed view; afterwards it is
            # fully in effect as one edition.
            self._commit_seq += 1
            commit_target = self._other_commit_slot()
            card.write(commit_target, F.build_commit_page(
                self._commit_seq, new_version, self._free))
            self._commit_active = commit_target
            self._version = new_version
            self._line_versions[axis_index][n] = new_version
            return new_version

    # ------------------------------------------------------------- reading
    def line(self, axis, n):
        axis_index = _validate_axis(axis)
        n = _validate_n(n)
        with self._lock:
            if axis_index == 0:
                base = n * F.GRID
                data = bytes(self._grid[base:base + F.GRID])
            else:
                data = bytes(self._grid[row * F.GRID + n]
                             for row in range(F.GRID))
            return self._version, data, F.longest_defect(data)

    # ------------------------------------------------------------- handover
    def compact(self, blank_card):
        # A delivery card starts life fully zero; any non-zero page 0 means
        # the caller handed us a card that already holds data.
        if blank_card.read(0) != _zero_line():
            raise ValueError("compact requires an all-zero blank card")

        with self._lock:
            edition = self._version
            snapshot = bytes(self._grid)
            line_versions = [list(row) for row in self._line_versions]

        next_page = F.DATA_BASE
        index_pages = [
            [_LineIndexState() for _ in range(F.N_LINE_IDX_PER_AXIS)]
            for _ in F.AXES]
        dirty = [set(), set()]

        for axis_index in range(len(F.AXES)):
            for n in range(F.GRID):
                line_version = line_versions[axis_index][n]
                if line_version == 0:
                    continue
                if axis_index == 0:
                    payload = snapshot[n * F.GRID:(n + 1) * F.GRID]
                else:
                    payload = bytes(snapshot[row * F.GRID + n]
                                    for row in range(F.GRID))
                blank_card.write(next_page, payload)
                logical, slot = F.line_location(axis_index, n)
                index_pages[axis_index][logical].entries[slot] = (
                    line_version, next_page)
                dirty[axis_index].add(logical)
                next_page += 1

        # Materialize the frozen plate into the same block-page geometry.
        for block_index in range(F.N_BLOCKS):
            top = block_index * F.ROWS_PER_BLOCK
            rows_in_block = min(F.ROWS_PER_BLOCK, F.GRID - top)
            for chunk in range(F.N_CHUNKS):
                left = chunk * F.COLS_PER_CHUNK
                payload = bytearray(F.BLOCK_PAYLOAD)
                for r in range(rows_in_block):
                    row = top + r
                    base = row * F.GRID + left
                    payload[r * F.COLS_PER_CHUNK:
                            (r + 1) * F.COLS_PER_CHUNK] = snapshot[
                        base:base + F.COLS_PER_CHUNK]
                blank_card.write(
                    F.block_physical(block_index, chunk),
                    F.build_block_page(1, block_index, chunk, bytes(payload)))

        for axis_index in range(len(F.AXES)):
            kind = F.KIND_H if axis_index == 0 else F.KIND_V
            for logical in sorted(dirty[axis_index]):
                state = index_pages[axis_index][logical]
                blank_card.write(
                    F.line_index_physical(axis_index, logical, 0),
                    F.build_line_index_page(
                        kind, 1, logical, state.entries))

        # Commit is the final write; a card killed before it reads as edition
        # 0 and may simply be discarded.
        blank_card.write(0, F.build_commit_page(1, edition, next_page))
        return edition


def inspect(card, axis, n):
    """Read-only view of a stopped work card or a completed delivery card.

    Never writes. The materialized block pages are the authoritative plate,
    so both reading directions are served directly from them:

    H profile = 2 commit + N_CHUNKS block pages (one per column chunk of the
                row's block), at most 34 transferred pages;
    V profile = 2 commit + N_BLOCKS block pages (the cell for column n in
                every block), at most 35 transferred pages.

    A torn block page (an unrepaired hard-stopped card) raises a clear error;
    reopening the work card rebuilds every block page from committed lines.
    """
    axis_index = _validate_axis(axis)
    n = _validate_n(n)

    version = 0
    commit_best = None
    for page_no in range(F.COMMIT_PAGES):
        parsed = F.parse_commit_page(card.read(page_no))
        if parsed is not None and (commit_best is None
                                   or parsed[0] > commit_best[0]):
            commit_best = parsed
    if commit_best is not None:
        _seq, version, _free = commit_best

    if version == 0:
        return 0, _zero_line(), None

    data = bytearray(F.GRID)
    populated = 0

    if axis_index == 0:
        # One block page per column chunk covers the whole requested row.
        target_block = n // F.ROWS_PER_BLOCK
        in_block_row = n % F.ROWS_PER_BLOCK
        for chunk in range(F.N_CHUNKS):
            parsed = F.parse_block_page(
                card.read(F.block_physical(target_block, chunk)))
            if parsed is None:
                raise ValueError(
                    "corrupt card: torn block page; reopen the work card to "
                    "rebuild materialized blocks before inspecting")
            _seq, block_index, chunk_idx, payload = parsed
            if block_index != target_block or chunk_idx != chunk:
                raise ValueError("corrupt card: block page identity mismatch")
            left = chunk * F.COLS_PER_CHUNK
            start = in_block_row * F.COLS_PER_CHUNK
            data[left:left + F.COLS_PER_CHUNK] = payload[
                start:start + F.COLS_PER_CHUNK]
            populated += 1
    else:
        # One block page per row block contributes the single cell for the
        # requested column. Blocks never overlap, so each row is filled once.
        target_chunk = n // F.COLS_PER_CHUNK
        in_chunk_col = n % F.COLS_PER_CHUNK
        for block_index in range(F.N_BLOCKS):
            top = block_index * F.ROWS_PER_BLOCK
            rows_in_block = min(F.ROWS_PER_BLOCK, F.GRID - top)
            parsed = F.parse_block_page(
                card.read(F.block_physical(block_index, target_chunk)))
            if parsed is None:
                raise ValueError(
                    "corrupt card: torn block page; reopen the work card to "
                    "rebuild materialized blocks before inspecting")
            _seq, bi, chunk_idx, payload = parsed
            if bi != block_index or chunk_idx != target_chunk:
                raise ValueError("corrupt card: block page identity mismatch")
            for r in range(rows_in_block):
                data[top + r] = payload[r * F.COLS_PER_CHUNK + in_chunk_col]
                populated += 1

    if populated == 0:
        return version, _zero_line(), None
    return version, bytes(data), F.longest_defect(data)



# ------------------------------------------------------------- open / sharing
_sessions = weakref.WeakKeyDictionary()
_sessions_guard = threading.Lock()


def open_card(card):
    if not (hasattr(card, "read") and hasattr(card, "write")):
        raise ValueError("card must provide read(p) and write(p, page)")
    with _sessions_guard:
        session = _sessions.get(card)
        if session is None:
            session = Session(card)
            _sessions[card] = session
        return session
