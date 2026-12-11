"""File-backed cards and fault-injection wrappers used by the demo.

A :class:`FileCard` is the real persistent medium: pages live in one file,
unwritten pages read back as all-zero bytes, and every write is fsynced so a
SIGKILL leaves exactly the bytes that had reached the disk.

The spec's crash model says a killed page write may leave an arbitrary prefix
of the new page followed by the remainder of the old page.  :class:`PauseCard`
reproduces that model deliberately, either blocking until a resume marker
appears (the half-page pause) or terminating the worker after the prefix.
"""

import os
import time

PAGE_SIZE = 1024


class FileCard:
    """A card addressed by non-negative page number, backed by one file."""

    def __init__(self, path):
        self.path = path
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        existed = os.path.exists(path)
        self._fh = open(path, "r+b" if existed else "w+b")

    def read(self, p):
        if not isinstance(p, int) or isinstance(p, bool) or p < 0:
            raise ValueError("page number must be a non-negative int")
        self._fh.seek(p * PAGE_SIZE)
        chunk = self._fh.read(PAGE_SIZE)
        if len(chunk) < PAGE_SIZE:
            # Unwritten tail of the file behaves like zero-filled pages.
            chunk = chunk + b"\x00" * (PAGE_SIZE - len(chunk))
        return chunk

    def write(self, p, page):
        if not isinstance(p, int) or isinstance(p, bool) or p < 0:
            raise ValueError("page number must be a non-negative int")
        if not isinstance(page, (bytes, bytearray)) or len(page) != PAGE_SIZE:
            raise ValueError("a page is exactly 1024 bytes")
        self._fh.seek(p * PAGE_SIZE)
        self._fh.write(bytes(page))
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def write_prefix(self, p, prefix):
        """Write only a prefix; the old suffix (or zero fill) stays in place."""
        self._fh.seek(p * PAGE_SIZE)
        self._fh.write(bytes(prefix))
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def close(self):
        self._fh.close()


class CountingCard:
    """Counts transferred pages; repeated transfers of a page count again."""

    def __init__(self, card):
        self._card = card
        self.reads = 0
        self.writes = 0
        self.read_pages = []
        self.written_pages = []

    def read(self, p):
        self.reads += 1
        self.read_pages.append(p)
        return self._card.read(p)

    def write(self, p, page):
        self.writes += 1
        self.written_pages.append(p)
        return self._card.write(p, page)

    def write_prefix(self, p, prefix):
        return self._card.write_prefix(p, prefix)

    def totals(self):
        return {"reads": self.reads, "writes": self.writes}


class WorkerHalted(Exception):
    """Raised after a prefix-only fault write when the worker must die."""


class PauseCard:
    """Inject the spec's torn-page fault at chosen page writes.

    rules: mapping ``page_number -> rule`` where a rule is a dict with:

    * ``prefix``: number of bytes of the new page to land (1..1023);
    * ``mode``: ``"block"`` (wait for ``resume_marker`` to appear, then finish
      the full page write) or ``"die"`` (keep the torn page and raise);
    * ``resume_marker``: file path watched in block mode.
    """

    def __init__(self, card, rules, on_pause=None):
        self._card = card
        self._rules = rules
        self._on_pause = on_pause
        self._seen = {}
        # Faults only fire while armed; the worker arms the card around the
        # compact() handover so ordinary scan block materialization is untouched.
        self.armed = False

    def arm(self):
        self.armed = True

    def disarm(self):
        self.armed = False

    def read(self, p):
        return self._card.read(p)

    def write(self, p, page):
        rule = self._rules.get(p)
        times = self._seen.get(p, 0)
        self._seen[p] = times + 1
        if rule is None or times > 0 or not self.armed:
            return self._card.write(p, page)

        prefix_len = rule["prefix"]
        self._card.write_prefix(p, page[:prefix_len])
        if self._on_pause is not None:
            self._on_pause(p, prefix_len)
        if rule["mode"] == "die":
            raise WorkerHalted(
                f"worker terminated after {prefix_len}-byte prefix of page {p}")
        marker = rule["resume_marker"]
        while not os.path.exists(marker):
            time.sleep(0.05)
        return self._card.write(p, page)
