"""Full regression suite for gridscan (run: python3 -m unittest tests)."""

import os
import random
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gridscan
from gridscan._format import DATA_BASE, PAGE_SIZE
from gridscan_demo.cards import CountingCard, FileCard, PauseCard, WorkerHalted

GRID = 1024


class MemoryCard:
    """In-memory card: unwritten pages read as zero, pages may be torn."""

    def __init__(self, kill_on=None):
        self.pages = {}
        self.reads = 0
        self.writes = 0
        self.kill_on = kill_on  # (page, prefix_len) one-shot rule

    def read(self, p):
        self.reads += 1
        return bytes(self.pages.get(p, b"\x00" * PAGE_SIZE))

    def write(self, p, page):
        self.writes += 1
        if self.kill_on is not None:
            target_page, prefix = self.kill_on
            if p == target_page:
                old = self.pages.get(p, b"\x00" * PAGE_SIZE)
                self.pages[p] = page[:prefix] + old[prefix:]
                rule = self.kill_on
                self.kill_on = None
                raise WorkerHalted(f"torn write page {p} prefix {prefix}")
        self.pages[p] = bytes(page)


class ReopenCard:
    """A fresh process view of the same physical medium.

    Reopen deliberately returns a new Python object so gridscan's per-process
    session cache cannot serve the old session; the backing page store is the
    exact dictionary the killed process left behind, torn prefixes included.
    """

    def __init__(self, store):
        self.store = store

    def read(self, p):
        self.store.reads += 1
        return bytes(self.store.pages.get(p, b"\x00" * PAGE_SIZE))

    def write(self, p, page):
        self.store.writes += 1
        self.store.pages[p] = bytes(page)


def line(value):
    return bytes([value]) * PAGE_SIZE


def make_vertical(value, row=None):
    data = bytearray(PAGE_SIZE)
    if row is not None:
        data[row] = value
    return bytes(data)


class TestBasics(unittest.TestCase):
    def test_all_zero_card(self):
        card = MemoryCard()
        s = gridscan.open(card)
        for axis in ("H", "V"):
            version, data, segment = s.line(axis, 0)
            self.assertEqual(version, 0)
            self.assertEqual(data, b"\x00" * PAGE_SIZE)
            self.assertIsNone(segment)
            version, data, segment = s.line(axis, 1023)
            self.assertEqual((version, segment), (0, None))
        # inspect agrees on a fresh, never-written card
        version, data, segment = gridscan.inspect(card, "H", 5)
        self.assertEqual((version, segment), (0, None))
        self.assertEqual(data, b"\x00" * PAGE_SIZE)

    def test_scan_returns_consecutive_editions(self):
        s = gridscan.open(MemoryCard())
        self.assertEqual(s.scan("H", 0, line(1)), 1)
        self.assertEqual(gridscan.scan(s._card, "V", 0, line(2)), 2)
        self.assertEqual(s.scan("H", 1023, line(3)), 3)

    def test_open_shares_instance(self):
        card = MemoryCard()
        self.assertIs(gridscan.open(card), gridscan.open(card))

    def test_crossing_last_writer_wins(self):
        card = MemoryCard()
        s = gridscan.open(card)
        s.scan("H", 17, line(7))
        s.scan("V", 20, make_vertical(200, 17))
        s.scan("V", 21, make_vertical(201, 17))
        _, data, segment = s.line("H", 17)
        self.assertEqual(data[17:22], bytes([7, 7, 7, 200, 201]))
        self.assertEqual(segment, (20, 2))
        _, v20, seg20 = s.line("V", 20)
        self.assertEqual(v20[17], 200)
        self.assertEqual(seg20, (17, 1))
        # independent read-only head on the same card matches
        iv, idata, iseg = gridscan.inspect(card, "H", 17)
        self.assertEqual(iv, 3)
        self.assertEqual(idata, data)
        self.assertEqual(iseg, (20, 2))
        # and matches in the other reading direction as well
        self.assertEqual(gridscan.inspect(card, "V", 20)[1][17], 200)
        self.assertEqual(gridscan.inspect(card, "V", 21)[1][17], 201)

    def test_rescan_replaces_whole_line_and_defects_clear(self):
        s = gridscan.open(MemoryCard())
        s.scan("H", 17, line(7))
        s.scan("V", 20, make_vertical(200, 17))
        s.scan("V", 21, make_vertical(201, 17))
        self.assertEqual(s.line("H", 17)[2], (20, 2))
        # the whole H line is re-signed and wins every crossing on that row,
        # including the points the vertical lines had measured (last writer)
        s.scan("H", 17, line(9))
        _, data, segment = s.line("H", 17)
        self.assertEqual(set(data), {9})
        self.assertIsNone(segment)
        self.assertEqual(s.line("V", 20)[1][17], 9)
        self.assertEqual(s.line("V", 21)[1][17], 9)
        # other rows of the V lines keep their own (zero) measurements
        self.assertEqual(s.line("V", 20)[1][16], 0)

    def test_threshold_and_tie_earliest(self):
        s = gridscan.open(MemoryCard())
        data = bytearray(1024)
        data[10:13] = [127, 128, 128]      # run at 11, len 2
        data[100:102] = [255, 255]         # run at 100, len 2 -> tie, earliest
        s.scan("H", 0, bytes(data))
        self.assertEqual(s.line("H", 0)[2], (11, 2))

    def test_full_defect_line(self):
        s = gridscan.open(MemoryCard())
        s.scan("H", 1, line(255))
        self.assertEqual(s.line("H", 1)[2], (0, 1024))


class TestValidation(unittest.TestCase):
    def setUp(self):
        self.s = gridscan.open(MemoryCard())

    def test_bad_axis(self):
        for bad in ("h", "v", "x", 1, None, b"H"):
            with self.assertRaises(ValueError):
                self.s.scan(bad, 0, line(0))
            with self.assertRaises(ValueError):
                self.s.line(bad, 0)
            with self.assertRaises(ValueError):
                gridscan.inspect(MemoryCard(), bad, 0)

    def test_bad_n(self):
        for bad in (-1, 1024, 1.0, "0", None, True):
            with self.assertRaises(ValueError):
                self.s.scan("H", bad, line(0))
            with self.assertRaises(ValueError):
                self.s.line("V", bad)
            with self.assertRaises(ValueError):
                gridscan.inspect(MemoryCard(), "H", bad)

    def test_bad_data_preserves_edition(self):
        before = self.s.scan("H", 0, line(5))
        for bad in (b"x" * 1023, b"x" * 1025, bytearray(1024),
                    memoryview(b"x" * 1024), "x" * 1024, None, 1024):
            with self.assertRaises(ValueError):
                self.s.scan("H", 1, bad)
        self.assertEqual(self.s.line("H", 0)[0], before)
        self.assertEqual(self.s.line("H", 1)[1], b"\x00" * 1024)


class TestPageBudgets(unittest.TestCase):
    def test_scan_write_budget(self):
        # Block geometry: an H scan materializes one block page per column
        # chunk of its block; a V scan materializes one block page per block.
        from gridscan._format import N_BLOCKS, N_CHUNKS
        h_writes = 1 + N_CHUNKS + 1 + 1   # line + block pages + index + commit
        v_writes = 1 + N_BLOCKS + 1 + 1
        card = MemoryCard()
        s = gridscan.open(card)
        before = card.writes
        s.scan("H", 0, line(1))
        self.assertEqual(card.writes - before, h_writes)
        self.assertLessEqual(card.writes - before, 64)
        for k in range(1, 30):
            before = card.writes
            s.scan("V", k, make_vertical(200, row=k))
            self.assertEqual(card.writes - before, v_writes)
            self.assertLessEqual(card.writes - before, 64)
        before = card.writes
        s.scan("H", 50, line(9))
        self.assertEqual(card.writes - before, h_writes)

    def test_inspect_reads_bounded_pages_both_directions(self):
        from gridscan._format import N_BLOCKS, N_CHUNKS
        work = MemoryCard()
        s = gridscan.open(work)
        for k in range(60):
            s.scan("H", k, line(1 + (k % 200)))
            s.scan("V", k, make_vertical(128, row=k))
        v_reads = 2 + N_BLOCKS   # commit pair + one block page per row block
        h_reads = 2 + N_CHUNKS   # commit pair + one block page per column chunk
        for n in (0, 59, 1023):
            head = CountingCard(work)
            gridscan.inspect(head, "V", n)
            self.assertLessEqual(head.reads, v_reads)
            self.assertLessEqual(head.reads, 64)
            self.assertEqual(head.writes, 0)
        for n in (0, 59, 1023):
            head = CountingCard(work)
            gridscan.inspect(head, "H", n)
            self.assertLessEqual(head.reads, h_reads)
            self.assertLessEqual(head.reads, 64)
            self.assertEqual(head.writes, 0)
        # repeated transfers count again
        head = CountingCard(work)
        gridscan.inspect(head, "V", 0)
        first = head.reads
        gridscan.inspect(head, "V", 0)
        self.assertEqual(head.reads, 2 * first)

    def test_h_inspect_crossings_correct_and_bounded(self):
        from gridscan._format import N_CHUNKS
        card = MemoryCard()
        s = gridscan.open(card)
        s.scan("H", 17, line(7))
        columns = list(range(30))
        for col in columns:
            vertical = bytearray(1024)
            vertical[17] = 128 + (col % 100)
            s.scan("V", col, bytes(vertical))
        head = CountingCard(card)
        version, data, segment = gridscan.inspect(head, "H", 17)
        self.assertEqual(version, 1 + len(columns))
        for col in columns:
            self.assertEqual(data[col], 128 + (col % 100))
        self.assertLessEqual(head.reads, 2 + N_CHUNKS)
        self.assertEqual(head.writes, 0)

    def test_rescan_history_keeps_profiles_exact_under_cap(self):
        card = MemoryCard()
        s = gridscan.open(card)
        s.scan("H", 17, line(7))
        for col in range(300):
            vertical = bytearray(1024)
            vertical[17] = 200
            s.scan("V", col % 1024, bytes(vertical))
        s.scan("H", 17, line(7))
        vertical = bytearray(1024)
        vertical[17] = 201
        s.scan("V", 21, bytes(vertical))
        head = CountingCard(card)
        version, data, segment = gridscan.inspect(head, "H", 17)
        self.assertEqual(data[21], 201)
        self.assertEqual(segment, (21, 1))
        self.assertLessEqual(head.reads, 64)
        self.assertEqual(head.writes, 0)

    def test_inspect_on_never_written_card_reads_commit_pair_only(self):
        head = CountingCard(MemoryCard())
        version, data, segment = gridscan.inspect(head, "V", 777)
        self.assertEqual((version, segment), (0, None))
        self.assertEqual(head.reads, 2)  # commit pair; no blocks touched


class TestDelivery(unittest.TestCase):
    def test_compact_freeze_and_reopen(self):
        work = MemoryCard()
        s = gridscan.open(work)
        s.scan("H", 17, line(7))
        s.scan("V", 20, make_vertical(200, 17))
        s.scan("V", 21, make_vertical(201, 17))
        blank = MemoryCard()
        edition = s.compact(blank)
        self.assertEqual(edition, 3)
        # work card keeps accepting scans after handover started/finished
        receipt = s.scan("H", 17, line(9))
        self.assertEqual(receipt, 4)
        # delivery card is frozen at edition 3
        v, data, segment = gridscan.inspect(blank, "H", 17)
        self.assertEqual((v, segment), (3, (20, 2)))
        self.assertEqual(data[20], 200)
        self.assertEqual(data[21], 201)
        self.assertEqual(gridscan.inspect(blank, "V", 20)[1][17], 200)
        # untouched lines remain zero and report the card edition
        v0, data0, seg0 = gridscan.inspect(blank, "H", 18)
        self.assertEqual((v0, seg0), (3, None))
        self.assertEqual(data0, b"\x00" * 1024)
        # delivery card can itself be reopened
        reopened = gridscan.open(blank)
        self.assertEqual(reopened.line("H", 17)[2], (20, 2))

    def test_compact_rejects_non_blank(self):
        s = gridscan.open(MemoryCard())
        s.scan("H", 0, line(1))
        used = MemoryCard()
        used.write(0, b"\x01" + b"\x00" * 1023)
        with self.assertRaises(ValueError):
            s.compact(used)

    def test_abandoned_delivery_reads_as_edition_zero(self):
        work = MemoryCard()
        s = gridscan.open(work)
        s.scan("H", 0, line(200))
        delivery = MemoryCard()
        delivery.kill_on = (DATA_BASE, 10)  # first data page, torn
        with self.assertRaises(WorkerHalted):
            s.compact(delivery)
        v, data, seg = gridscan.inspect(delivery, "H", 0)
        self.assertEqual(v, 0)
        self.assertIsNone(seg)


class TestCrashRecovery(unittest.TestCase):
    def _fresh(self, kill_on=None):
        card = MemoryCard(kill_on=kill_on)
        return card, gridscan.open(card)

    def test_kill_during_data_page_whole_scan_absent(self):
        card, s = self._fresh()
        s.scan("H", 0, line(5))  # line page + block page
        next_free = s._free
        card.kill_on = (next_free, 12)  # next line page, torn mid-write
        with self.assertRaises(WorkerHalted):
            s.scan("H", 1, line(6))
        # A brand-new process opens the same card
        s2 = gridscan.open(ReopenCard(card))
        self.assertEqual(s2.line("H", 0)[0], 1)
        self.assertEqual(s2.line("H", 1)[1], b"\x00" * 1024)
        # next scan continues with the recovered edition
        self.assertEqual(s2.scan("H", 1, line(6)), 2)
        self.assertEqual(s2.line("H", 1)[1], line(6))

    def test_kill_during_index_page_whole_scan_absent(self):
        from gridscan._format import line_location, line_index_physical
        card, s = self._fresh()
        s.scan("H", 0, line(5))
        # Target the double-buffered H line-index page that H1023 will write.
        logical, _slot = line_location(0, 1023)
        target = line_index_physical(0, logical, 0)
        card.kill_on = (target, 400)
        with self.assertRaises(WorkerHalted):
            s.scan("H", 1023, line(6))
        s2 = gridscan.open(ReopenCard(card))
        self.assertEqual(s2.line("H", 0)[0], 1)
        self.assertEqual(s2.line("H", 1023)[1], b"\x00" * 1024)
        self.assertEqual(s2.scan("V", 9, line(7)), 2)

    def test_kill_during_commit_whole_scan_takes_effect(self):
        card, s = self._fresh()
        s.scan("H", 0, line(5))
        card.kill_on = (1, 30)  # commit slot 1 torn -> index landed, commit not
        with self.assertRaises(WorkerHalted):
            s.scan("H", 1, line(6))
        s2 = gridscan.open(ReopenCard(card))  # roll-forward recovery
        self.assertEqual(s2.line("H", 0)[0], 2)
        self.assertEqual(s2.line("H", 1)[1], line(6))
        # inspect and line agree
        self.assertEqual(gridscan.inspect(ReopenCard(card), "H", 1)[1],
                         line(6))
        self.assertEqual(s2.scan("H", 2, line(8)), 3)

    def test_repeated_crash_recovery_chain(self):
        card = MemoryCard()
        s = gridscan.open(card)
        s.scan("H", 0, line(10))
        for k in range(1, 12):
            phase = k % 3
            if phase == 0:
                card.kill_on = (DATA_BASE + k, 7)       # data page
            elif phase == 1:
                card.kill_on = (DATA_BASE - 2, 99)      # index page
            else:
                card.kill_on = (0, 50)                  # commit slot
            try:
                s.scan("H", k, line(10 + k))
            except WorkerHalted:
                pass
            s = gridscan.open(ReopenCard(card))
        # every acknowledged scan is present with its data
        for k in range(1, 12):
            data = s.line("H", k)[1]
            self.assertTrue(set(data).issubset({0, 10 + k}))

    def test_file_card_torn_prefix_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "work.card")
            raw = FileCard(path)
            s = gridscan.open(raw)
            s.scan("H", 17, line(7))
            s.scan("V", 20, make_vertical(200, 17))
            raw.close()

            # new process, fault injected at commit time.
            # scans 1 and 2 used commit slots 0 and 1, so the next lands on 0.
            raw2 = FileCard(path)
            fault = PauseCard(raw2, {0: {"prefix": 17, "mode": "die",
                                         "resume_marker": ""}})
            fault.arm()
            s2 = gridscan.open(fault)
            with self.assertRaises(WorkerHalted):
                s2.scan("V", 21, make_vertical(201, 17))
            raw2.close()

            # third process reopens the directory; roll-forward makes the
            # whole unacknowledged scan take effect (never a half-visible line)
            raw3 = FileCard(path)
            s3 = gridscan.open(raw3)
            self.assertEqual(s3.line("H", 17)[0], 3)
            self.assertEqual(s3.line("H", 17)[2], (20, 2))
            self.assertEqual(s3.line("V", 20)[1][17], 200)
            self.assertEqual(s3.line("V", 21)[1][17], 201)  # scan took effect
            self.assertEqual(s3.scan("H", 5, line(9)), 4)
            raw3.close()

    def test_torn_block_page_rebuilt_on_reopen(self):
        # A hard stop can leave a single-buffered block page half-written.
        # inspect on the raw card reports the torn page clearly; reopening the
        # work card rebuilds every block from committed line history.
        from gridscan._format import ROWS_PER_BLOCK, block_physical
        card = MemoryCard()
        s = gridscan.open(card)
        s.scan("H", 17, line(7))
        s.scan("V", 20, make_vertical(200, 17))
        # Tear the block page that the next H scan will materialize first.
        fault_page = block_physical(17 // ROWS_PER_BLOCK, 0)
        card.kill_on = (fault_page, 123)
        with self.assertRaises(WorkerHalted):
            s.scan("H", 17, line(7))
        # The raw (unrepaired) card's torn block fails its CRC on inspect.
        with self.assertRaises(ValueError):
            gridscan.inspect(ReopenCard(card), "H", 17)
        # A fresh process reopens and rebuilds all block pages. The torn scan
        # died before its line index/commit landed, so it is wholly absent.
        s2 = gridscan.open(ReopenCard(card))
        version, data, segment = s2.line("H", 17)
        self.assertEqual(version, 2)
        self.assertEqual(segment, (20, 1))
        self.assertEqual(data[20], 200)
        rebuilt = CountingCard(card)
        iv, idata, iseg = gridscan.inspect(rebuilt, "H", 17)
        self.assertEqual((iv, iseg), (2, (20, 1)))
        self.assertEqual(idata, data)
        # the next scan continues from the recovered edition
        self.assertEqual(s2.scan("H", 17, line(9)), 3)


class TestRandomAndConcurrency(unittest.TestCase):
    def test_randomized_crossings_match_reference(self):
        rng = random.Random(20261211)
        card = MemoryCard()
        s = gridscan.open(card)
        grid = bytearray(1024 * 1024)
        edition = 0
        for _ in range(120):
            axis = rng.choice("HV")
            n = rng.randrange(1024)
            data = bytes(rng.randrange(256) for _ in range(1024))
            edition += 1
            s.scan(axis, n, data)
            if axis == "H":
                grid[n * 1024:(n + 1) * 1024] = data
            else:
                for row, value in enumerate(data):
                    grid[row * 1024 + n] = value
        for _ in range(40):
            axis = rng.choice("HV")
            n = rng.randrange(1024)
            _, data, segment = s.line(axis, n)
            if axis == "H":
                expect = bytes(grid[n * 1024:(n + 1) * 1024])
            else:
                expect = bytes(grid[row * 1024 + n] for row in range(1024))
            self.assertEqual(data, expect)
            # reference longest-defect computation
            runs, start, run = [], -1, 0
            best = None
            for i, value in enumerate(expect):
                if value >= 128:
                    if run == 0:
                        start = i
                    run += 1
                    if best is None or run > best[1]:
                        best = (start, run)
                else:
                    run = 0
            self.assertEqual(segment, best)
        self.assertEqual(gridscan.inspect(card, "H", 0)[0], edition)

    def test_concurrent_scans_serialized_and_all_acknowledged(self):
        card = MemoryCard()
        s = gridscan.open(card)
        errors = []

        def worker(k):
            try:
                for j in range(25):
                    axis = "HV"[k % 2]
                    n = (k * 25 + j) % 1024
                    s.scan(axis, n, line(50 + ((k + j) % 200)))
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(worker, range(8)))
        self.assertFalse(errors)
        self.assertEqual(s.line("H", 0)[0], 200)
        # commit version is the authoritative edition counter
        self.assertEqual(s.line("V", 1023)[0], 200)

    def test_long_fuzz_inspect_matches_line_under_all_budgets(self):
        # Far more scans than the merge window, exercising block folding.
        rng = random.Random(424242)
        raw = MemoryCard()
        counter = CountingCard(raw)
        s = gridscan.open(counter)
        grid = bytearray(1024 * 1024)
        edition = 0
        max_scan_writes = 0
        for _ in range(400):
            axis = rng.choice("HV")
            n = rng.randrange(1024)
            payload = bytes(rng.randrange(256) for _ in range(1024))
            before = counter.writes
            edition += 1
            s.scan(axis, n, payload)
            max_scan_writes = max(max_scan_writes,
                                  counter.writes - before)
            if axis == "H":
                grid[n * 1024:(n + 1) * 1024] = payload
            else:
                for row, value in enumerate(payload):
                    grid[row * 1024 + n] = value
        # every individual signing stays within the 64-page write budget
        self.assertLessEqual(max_scan_writes, 64)

        # independent read head agrees with the live session, both directions,
        # and never exceeds the 64-page read budget
        for _ in range(60):
            axis = rng.choice("HV")
            n = rng.randrange(1024)
            head = CountingCard(raw)
            iv, idata, iseg = gridscan.inspect(head, axis, n)
            lv, ldata, lseg = s.line(axis, n)
            self.assertEqual(iv, lv)
            self.assertEqual(idata, ldata)
            self.assertEqual(iseg, lseg)
            self.assertLessEqual(head.reads, 64)
            self.assertEqual(head.writes, 0)
            if axis == "H":
                self.assertEqual(idata,
                                 bytes(grid[n * 1024:(n + 1) * 1024]))
            else:
                self.assertEqual(
                    idata,
                    bytes(grid[row * 1024 + n] for row in range(1024)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
