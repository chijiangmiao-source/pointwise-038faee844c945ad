"""On-card page layout for gridscan work / delivery cards.

The card is a flat array of 1024-byte pages addressed by a non-negative page
number. Nothing here touches the card; it only packs and parses pages.

The 1024 x 1024 plate is tiled into N_BLOCKS x N_CHUNKS block pages. Each
block page holds a ROWS_PER_BLOCK x COLS_PER_CHUNK rectangle of cells:

    block b   -> rows  b*ROWS_PER_BLOCK .. (b+1)*ROWS_PER_BLOCK - 1
    chunk c   -> cols  c*COLS_PER_CHUNK .. (c+1)*COLS_PER_CHUNK - 1

With ROWS_PER_BLOCK = COLS_PER_CHUNK = 32 every block page holds exactly
32 x 32 = 1024 cells, i.e. one full 1024-byte page after its header/CRC.

Why this geometry meets every hard page budget for any amplitude, re-scan
order and reading direction (each count is whole 1024-byte pages):

* A V line is one column. It changes one cell in every row block, i.e. one
  block page per block: N_BLOCKS block writes, plus one line page, one
  line-index page and one commit page = 32 + 3 = 35 pages <= 64.
* An H line is one row. It lies in a single block and crosses every column
  chunk of that block, again N_CHUNKS block writes + 3 = 35 pages <= 64.
* V profile read uses the line's own signed data page: 2 commit + 2
  line-index + 1 data = 5 pages.
* H profile read pulls one block page per block: 2 commit + N_BLOCKS = 34.

Block pages are single-buffered but CRC-protected and purely derived from the
append-only signed line pages. A torn block page (the process was killed in
the middle of its write) fails its CRC; reopening the card rebuilds every
block page from the committed line history, which restores the exact
committed plate. The commit page and line index are double-buffered, so the
atomic "whole scan in effect or wholly absent" boundary always survives.
"""

import struct
import zlib

PAGE_SIZE = 1024
GRID = 1024

AXES = ("H", "V")
DEFECT_THRESHOLD = 128

# ---------------------------------------------------------------- geometry
# Each block page is a ROWS_PER_BLOCK x COLS_PER_CHUNK rectangle. The product
# plus the 12-byte block header and 4-byte CRC must fit a 1024-byte page:
# 12 + 31*32 + 4 = 1008 <= 1024.
ROWS_PER_BLOCK = 31
COLS_PER_CHUNK = 32
N_BLOCKS = (GRID + ROWS_PER_BLOCK - 1) // ROWS_PER_BLOCK  # 33 (last partial)
N_CHUNKS = GRID // COLS_PER_CHUNK                          # 32
assert ROWS_PER_BLOCK * COLS_PER_CHUNK == 992
assert 12 + ROWS_PER_BLOCK * COLS_PER_CHUNK + 4 <= PAGE_SIZE
BLOCK_PAYLOAD = ROWS_PER_BLOCK * COLS_PER_CHUNK  # 992 cells per block page
BLOCK_PAGES = N_BLOCKS * N_CHUNKS                # single-buffered block pages

# ------------------------------------------------------------------ commit
COMMIT_MAGIC = 0x47434D54  # "GCMT"
COMMIT_HEADER = struct.Struct("<IIII")  # magic, seq, version, free_page
COMMIT_CRC_OFF = PAGE_SIZE - 4

# --------------------------------------------------------------- line index
INDEX_MAGIC = 0x47494458  # "GIDX"
# magic, seq, logical_page, kind (1 = H lines, 2 = V lines)
INDEX_HEADER = struct.Struct("<IIHB")
KIND_H = 1
KIND_V = 2
INDEX_ENTRY = struct.Struct("<II")        # (line_version, data_page)
INDEX_ENTRY_SIZE = INDEX_ENTRY.size        # 8
# H and V each get their own double-buffered index region with 64 entries per
# logical page, so a horizontal and a vertical line can never share a slot.
LINE_ENTRIES_PER_PAGE = 64
N_LINE_IDX_PER_AXIS = GRID // LINE_ENTRIES_PER_PAGE  # 16
N_LINE_IDX = 2 * N_LINE_IDX_PER_AXIS                  # 32 logical pages

# -------------------------------------------------------------- block pages
BLOCK_MAGIC = 0x47424C4B  # "GBLK"
# magic, seq, block_index, chunk
BLOCK_HEADER = struct.Struct("<IIHH")

COMMIT_PAGES = 2
# Two axes, each N_LINE_IDX_PER_AXIS logical pages with two physical slots.
LINE_INDEX_PAGES = 2 * 2 * N_LINE_IDX_PER_AXIS
LINE_INDEX_BASE = COMMIT_PAGES
BLOCK_BASE = LINE_INDEX_BASE + LINE_INDEX_PAGES
DATA_BASE = BLOCK_BASE + BLOCK_PAGES


def page_crc(body):
    """CRC32 over every byte of a page except its trailing CRC word."""
    return zlib.crc32(body[:COMMIT_CRC_OFF]) & 0xFFFFFFFF


def build_commit_page(seq, version, free_page):
    page = bytearray(PAGE_SIZE)
    COMMIT_HEADER.pack_into(page, 0, COMMIT_MAGIC, seq, version, free_page)
    struct.pack_into("<I", page, COMMIT_CRC_OFF, page_crc(page))
    return bytes(page)


def parse_commit_page(page):
    """Return (seq, version, free_page) or None if the page is invalid."""
    if not isinstance(page, (bytes, bytearray)) or len(page) != PAGE_SIZE:
        return None
    if struct.unpack_from("<I", page, COMMIT_CRC_OFF)[0] != page_crc(page):
        return None
    magic, seq, version, free_page = COMMIT_HEADER.unpack_from(page, 0)
    if magic != COMMIT_MAGIC:
        return None
    return seq, version, free_page


def _line_entry_offset(slot):
    return INDEX_HEADER.size + slot * INDEX_ENTRY_SIZE


def build_line_index_page(kind, seq, logical_page, entries):
    page = bytearray(PAGE_SIZE)
    INDEX_HEADER.pack_into(page, 0, INDEX_MAGIC, seq, logical_page, kind)
    for slot, (line_version, data_page) in enumerate(entries):
        INDEX_ENTRY.pack_into(page, _line_entry_offset(slot),
                              line_version, data_page)
    struct.pack_into("<I", page, COMMIT_CRC_OFF, page_crc(page))
    return bytes(page)


def parse_line_index_page(page):
    """Return (kind, seq, logical_page, entries) or None if invalid."""
    if not isinstance(page, (bytes, bytearray)) or len(page) != PAGE_SIZE:
        return None
    if struct.unpack_from("<I", page, COMMIT_CRC_OFF)[0] != page_crc(page):
        return None
    magic, seq, logical_page, kind = INDEX_HEADER.unpack_from(page, 0)
    if magic != INDEX_MAGIC or kind not in (KIND_H, KIND_V) \
            or not (0 <= logical_page < N_LINE_IDX_PER_AXIS):
        return None
    entries = [
        INDEX_ENTRY.unpack_from(page, _line_entry_offset(slot))
        for slot in range(LINE_ENTRIES_PER_PAGE)
    ]
    return kind, seq, logical_page, entries


def line_location(axis_index, n):
    """Line-index (logical page, slot) within the axis's own region."""
    return divmod(n, LINE_ENTRIES_PER_PAGE)


def line_index_physical(axis_index, logical, double_slot):
    region = 2 * N_LINE_IDX_PER_AXIS * axis_index
    return LINE_INDEX_BASE + region + 2 * logical + double_slot


def block_physical(block_index, chunk):
    """Single-buffered physical page of block page (block_index, chunk)."""
    return BLOCK_BASE + block_index * N_CHUNKS + chunk


def block_and_chunk_for_cell(row, column):
    """Return (block_index, chunk) owning the cell at (row, column)."""
    return row // ROWS_PER_BLOCK, column // COLS_PER_CHUNK


def build_block_page(seq, block_index, chunk, payload):
    """Pack one 32 x 32 block page. ``payload`` is 1024 cells row-major."""
    if len(payload) != BLOCK_PAYLOAD:
        raise ValueError("block page payload must be 32 x 32 cells")
    page = bytearray(PAGE_SIZE)
    BLOCK_HEADER.pack_into(page, 0, BLOCK_MAGIC, seq, block_index, chunk)
    page[BLOCK_HEADER.size:BLOCK_HEADER.size + BLOCK_PAYLOAD] = payload
    struct.pack_into("<I", page, COMMIT_CRC_OFF, page_crc(page))
    return bytes(page)


def parse_block_page(page):
    """Return (seq, block_index, chunk, payload) or None if invalid."""
    if not isinstance(page, (bytes, bytearray)) or len(page) != PAGE_SIZE:
        return None
    if struct.unpack_from("<I", page, COMMIT_CRC_OFF)[0] != page_crc(page):
        return None
    magic, seq, block_index, chunk = BLOCK_HEADER.unpack_from(page, 0)
    if magic != BLOCK_MAGIC or not (0 <= block_index < N_BLOCKS) \
            or not (0 <= chunk < N_CHUNKS):
        return None
    payload = bytes(page[BLOCK_HEADER.size:
                        BLOCK_HEADER.size + BLOCK_PAYLOAD])
    return seq, block_index, chunk, payload


def longest_defect(data):
    """Longest run of values >= DEFECT_THRESHOLD.

    Returns (zero-based start, count); ties resolve to the earliest run.
    Returns None when the whole line is defect-free.
    """
    best_start = None
    best_len = 0
    start = -1
    run = 0
    for i, value in enumerate(data):
        if value >= DEFECT_THRESHOLD:
            if run == 0:
                start = i
            run += 1
            if run > best_len:
                best_len = run
                best_start = start
        else:
            run = 0
    if best_start is None:
        return None
    return best_start, best_len
