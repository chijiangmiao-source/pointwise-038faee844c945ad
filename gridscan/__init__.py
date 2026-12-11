"""gridscan - crash-safe 1024x1024 plate line-scan signing and review.

Typical use::

    s = gridscan.open(work_card)      # shared by all threads of the process
    edition = s.scan("H", 17, line)   # signs a full 1024-byte measurement line
    edition, data, segment = s.line("H", 17)
    gridscan.inspect(any_card, "V", 3)   # read-only, works on a stopped card
    delivered_edition = s.compact(blank_card)

Module-level wrappers taking the card explicitly are provided as well::

    gridscan.scan(card, "H", 17, line)
    gridscan.line(card, "H", 17)
    gridscan.compact(card, blank_card)
"""

from ._core import Session, inspect, open_card
from ._format import DATA_BASE, DEFECT_THRESHOLD, GRID, PAGE_SIZE

__all__ = [
    "open",
    "scan",
    "line",
    "inspect",
    "compact",
    "Session",
    "GRID",
    "PAGE_SIZE",
    "DEFECT_THRESHOLD",
    "DATA_BASE",
]


def open(card):
    """Open a work card. Repeated calls in one process share one instance."""
    return open_card(card)


def scan(card, axis, n, data):
    """Module-level wrapper: sign ``data`` onto the session of ``card``."""
    return open_card(card).scan(axis, n, data)


def line(card, axis, n):
    """Module-level wrapper: read a profile from the session of ``card``."""
    return open_card(card).line(axis, n)


def compact(card, blank_card):
    """Module-level wrapper: hand one complete edition over to a blank card."""
    return open_card(card).compact(blank_card)
