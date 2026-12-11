# gridscan

Crash-safe signing and read-only review of a 1024 × 1024 plate of 1024-byte
measurement lines, stored on a card that is only ever accessed through
`card.read(p)` and `card.write(p, page)` over fixed 1024-byte pages.

## Public API

```python
import gridscan

session = gridscan.open(card)          # shared by all threads of one process
edition = session.scan("H", 17, data)  # sign a 1024-byte line; returns edition
edition, data, segment = session.line("V", 3)

gridscan.inspect(card, "H", 17)        # read-only; works on a stopped work
                                       # card or a completed delivery card

delivered_edition = session.compact(blank_card)  # freeze one edition
```

Module-level wrappers `gridscan.scan(card, ...)`, `gridscan.line(card, ...)`
and `gridscan.compact(card, blank_card)` are provided as well.

* `scan(axis, n, data)`: `axis` is `"H"` or `"V"`, `n` is an int in 0..1023,
  `data` is exactly 1024 `bytes`. H data is ordered by ascending column, V
  data by ascending row. It returns the plate-wide edition, counted from 1.
  Each crossing keeps the latest signed line through it; the whole line takes
  effect in a single edition.
* `line(axis, n)` returns `(edition, bytes, segment)` where `segment` is the
  longest continuous run of values ≥ 128 as `(zero-based start, count)`,
  ties resolved to the earliest run, or `None` when defect-free.
* Invalid axis/line number, or wrong data type/length, raise `ValueError`
  without changing the current edition.
* An all-zero card starts at edition 0 with every amplitude equal to 0.

## On-card layout

See `gridscan/_format.py` for the exact constants.

* Two double-buffered **commit pages**: the valid page with the highest
  sequence number publishes the current edition.
* Two independent double-buffered **line-index regions** (one for H lines,
  one for V lines), 16 logical pages per axis, 64 entries each.
* A tiled **block region** materializing the whole plate. Each block page
  holds a 31 × 32 rectangle of cells. A V scan rewrites one block page per row
  block (33 pages); an H scan rewrites one block page per column chunk of its
  block (32 pages), plus the line/index/commit pages — every signing writes
  at most 37 pages, inside the 64-page cap.

### Page budgets (whole-page transfers, repeats counted)

* One signing: ≤ 37 written pages (always ≤ 64).
* Independent-head V profile: 2 commit + 33 block pages = 35 reads.
* Independent-head H profile: 2 commit + 32 block pages = 34 reads.

### Crash model

Every page ends with a CRC32, so a write interrupted by a hard stop (a prefix
of the new page followed by the old page's suffix) is always detectable.

* Commit and line-index pages are double-buffered: the previous good copy
  stays readable, and the highest valid sequence wins.
* Block pages are single-buffered but purely derived from the append-only
  signed line pages. Reopening a work card rebuilds every block page from the
  committed line history.
* A scan whose line index landed but whose commit did not is the single
  unacknowledged scan. Reopen makes the whole scan take effect (roll-forward)
  or, when it died earlier, leaves it wholly absent; it is never half-visible.
  The next scan continues from the recovered edition.

### Delivery cards

`compact(blank_card)` writes a self-contained frozen edition onto an all-zero
card. The commit page is written last; a card killed before it reads as
edition 0 and may simply be discarded. A delivery card uses the same block
geometry, so `inspect` serves both card kinds with the same page budgets.

## Tests

```
python3 -m unittest discover -s tests
```

## Demo

```
python3 -m gridscan_demo
```

Runs two scenarios on real file-backed cards under
`demo-runs/`: a release handover that pauses on a half-written delivery page,
and a hard-stop of the acquisition subprocess at the same pause point followed
by takeover from the original directory. Both print the live read receipts,
the work/delivery editions, defect segments and the measured page counts.
