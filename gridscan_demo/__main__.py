"""Demo orchestration for gridscan.

Run from the repository root::

    python3 -I -m gridscan_demo

Scenario A "release": the delivery card stalls on a half-written page; while
the handover is paused the acquisition process re-scans row 17 and gets a
receipt; on resume the completed delivery card still carries the frozen
edition (segment (20, 2)).

Scenario B "crash": at the same pause point the acquisition subprocess is
SIGKILL. A fresh subprocess reopens the same work-card directory, reads the
re-scanned row 17 (all 9, no defect), then a mid-page kill during the next
scan demonstrates that the unacknowledged scan is wholly absent on reopen.
"""

import json
import os
import signal
import subprocess
import sys
import time

# Allow ``python3 -m gridscan_demo`` straight from a fresh checkout: make the
# repository root (the parent of this package) importable in every process,
# including the worker/takeover subprocesses spawned below.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import gridscan
from .cards import CountingCard, FileCard, PauseCard, WorkerHalted

PAGE = 1024
GRID = 1024
# compact() writes signed line pages starting at DATA_BASE; the demo's base
# plate has three signed lines, so DATA_BASE+1 is guaranteed to be written and
# sits well past all fixed index/block metadata pages.
from gridscan._format import DATA_BASE
PAUSE_PAGE = DATA_BASE + 1
PREFIX_LEN = 512


# --------------------------------------------------------------------- lines
def line_all(value):
    return bytes([value]) * GRID


def build_base_lines():
    """Row 17 all 7; columns 20 and 21 measure 200 and 201 at that row."""
    lines = [("H", 17, line_all(7))]
    for col, amp in ((20, 200), (21, 201)):
        vertical = bytearray(GRID)
        vertical[17] = amp
        lines.append(("V", col, bytes(vertical)))
    return lines


def write_json(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def wait_for(path, timeout=30):
    deadline = time.time() + timeout
    while not os.path.exists(path):
        if time.time() > deadline:
            raise RuntimeError(f"timeout waiting for {path}")
        time.sleep(0.05)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def section(title):
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


# ------------------------------------------------------------------- workers
def _raw_file_card(work_path):
    """The real medium, uncounted so the worker's own counters stay clean."""
    return FileCard(work_path)


def worker(args):
    work_path, delivery_path, run_dir, mode = args
    status = os.path.join(run_dir, "pause-status.json")
    # The release worker is resumed through this marker; the crash worker is
    # given a marker the parent never creates, so it stays parked on the torn
    # half-page until the parent's SIGKILL arrives.
    marker = os.path.join(run_dir, "resume" if mode == "release"
                          else "never-resume")

    # The work card is a plain file card; the torn-page fault is injected on
    # the delivery card, because compact() writes the handover copy there.
    # Both modes block after landing the prefix; only the parent decides
    # whether to resume (release) or SIGKILL (crash).
    work_card = _raw_file_card(work_path)

    # The rescan must happen while compact() is parked on its half-written
    # delivery page, so the delivered card freezes the pre-rescan edition
    # while the work card advances to the all-9 rescan edition.
    rescan_state = {"receipt": None}

    def on_pause(page, prefix):
        write_json(status, {"paused_page": page, "prefix_bytes": prefix})
        if mode == "release":
            rescan_state["receipt"] = session.scan("H", 17, line_all(9))

    delivery_raw = FileCard(delivery_path)
    delivery = PauseCard(
        delivery_raw,
        {PAUSE_PAGE: {
            "prefix": PREFIX_LEN,
            "mode": "block",
            "resume_marker": marker,
        }},
        on_pause=on_pause,
    )

    session = gridscan.open(work_card)
    receipts = []
    for axis, n, data in build_base_lines():
        receipts.append(session.scan(axis, n, data))

    # Delivery starts landing pages; arm the delivery-card fault for compact.
    delivery.arm()
    if mode == "release":
        # compact() blocks on its half page; the pause callback above signs
        # the all-9 rescan before the handover is allowed to finish.
        edition = session.compact(delivery)
        delivery.disarm()
        rescan_receipt = rescan_state["receipt"]
        write_json(os.path.join(run_dir, "receipts.json"), {
            "base_receipts": receipts,
            "compact_edition": edition,
            "rescan_receipt": rescan_receipt,
        })
        print(f"[worker] compact froze edition {edition}; "
              f"row-17 rescan receipt edition {rescan_receipt}")
    else:
        # The crash worker also re-scans row 17 to all 9 first, so reopening
        # after the SIGKILL reads all 9; then compact parks and gets killed.
        rescan_receipt = session.scan("H", 17, line_all(9))
        write_json(os.path.join(run_dir, "receipts.json"), {
            "base_receipts": receipts,
            "rescan_receipt": rescan_receipt,
        })
        session.compact(delivery)
        raise RuntimeError("crash worker should have been killed while paused")
    return 0


def takeover(args):
    work_path, run_dir, phase = args
    counter = CountingCard(FileCard(work_path))
    session = gridscan.open(counter)
    print(f"[takeover:{phase}] reopened work card, current edition = "
          f"{session.line('H', 0)[0]}")
    version, data, segment = session.line("H", 17)
    print(f"[takeover:{phase}] line H17 -> edition {version}, "
          f"unique amplitude {sorted(set(data))}, defect segment {segment}")

    if phase == "reopen":
        # Next scan gets fault-injected and SIGKILLs this process mid-page.
        # H5 lands in block (5 // ROWS_PER_BLOCK), column chunk 0; target that
        # materialized block page so the tear happens after the line page.
        from gridscan._format import ROWS_PER_BLOCK, block_physical
        fault_page = block_physical(5 // ROWS_PER_BLOCK, 0)
        killer = PauseCard(
            counter,
            {fault_page: {"prefix": 300, "mode": "die",
                          "resume_marker": ""}},
        )
        killer.arm()
        try:
            gridscan.open(killer).scan("H", 5, line_all(200))
        except WorkerHalted as exc:
            print(f"[takeover:{phase}] {exc}")
            return 0
        raise RuntimeError("fault injection did not trigger")
    return 0


# --------------------------------------------------------------- inspections
def inspect_card(path, axis, n, label):
    counter = CountingCard(FileCard(path))
    version, data, segment = gridscan.inspect(counter, axis, n)
    amps = sorted(set(data))
    print(f"  inspect {label} {axis}{n}: edition={version}, "
          f"distinct amplitudes={amps}, segment={segment}, "
          f"pages read={counter.reads} (<=64 required)")
    return version, data, segment, counter.reads


# ------------------------------------------------------------------ scenario
def run_release(work_path, delivery_path, run_dir):
    section("场景 A：放行交卡 —— 半页暂停期间复扫取得回执，随后放行")
    proc = subprocess.Popen(
        [sys.executable, "-m", "gridscan_demo", "worker",
         work_path, delivery_path, run_dir, "release"],
        cwd=os.getcwd(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    status = wait_for(os.path.join(run_dir, "pause-status.json"))
    print(f"[parent] worker paused after a {status['prefix_bytes']}-byte "
          f"prefix of page {status['paused_page']} (torn page on disk)")

    # While handover is paused, read the work card with an independent head.
    print("[parent] independent read head inspects the work card while paused:")
    inspect_card(work_path, "H", 17, "work card")
    inspect_card(work_path, "V", 20, "work card")
    inspect_card(work_path, "V", 21, "work card")

    marker = os.path.join(run_dir, "resume")
    with open(marker, "w", encoding="utf-8") as fh:
        fh.write("go\n")
    out, _ = proc.communicate(timeout=60)
    print(out, end="")
    if proc.returncode != 0:
        raise RuntimeError("release worker failed")

    receipts = wait_for(os.path.join(run_dir, "receipts.json"))
    print(f"[parent] base scan receipts (editions): "
          f"{receipts['base_receipts']}")
    print(f"[parent] rescan receipt during pause: "
          f"edition {receipts['rescan_receipt']}")

    print("[parent] after release, inspect both cards:")
    inspect_card(work_path, "H", 17, "work card   ")
    inspect_card(delivery_path, "H", 17, "delivery card")
    inspect_card(delivery_path, "V", 20, "delivery card")
    inspect_card(delivery_path, "V", 21, "delivery card")
    _, _, segment, _ = inspect_card(delivery_path, "H", 17,
                                    "delivery card")
    assert segment == (20, 2), "frozen edition must still report (20, 2)"
    print("[parent] OK: delivered card froze the earlier edition, "
          "segment (20, 2) retained")


def run_crash(work_path, delivery_path, run_dir):
    section("场景 B：同一暂停点强停采录子进程，从原目录接班")
    proc = subprocess.Popen(
        [sys.executable, "-m", "gridscan_demo", "worker",
         work_path, delivery_path, run_dir, "crash"],
        cwd=os.getcwd(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    status = wait_for(os.path.join(run_dir, "pause-status.json"))
    print(f"[parent] worker paused after a {status['prefix_bytes']}-byte "
          f"prefix of page {status['paused_page']}; sending SIGKILL")
    proc.send_signal(signal.SIGKILL)
    out, _ = proc.communicate(timeout=30)
    print(out, end="")
    assert proc.returncode == -signal.SIGKILL

    print("[parent] delivery card before completion is abandoned:")
    version, _, segment, reads = inspect_card(
        delivery_path, "H", 17, "discarded delivery card")
    assert version == 0 and segment is None

    take = subprocess.run(
        [sys.executable, "-m", "gridscan_demo", "takeover",
         work_path, run_dir, "reopen"],
        cwd=os.getcwd(), capture_output=True, text=True, check=False,
    )
    print(take.stdout, end="")
    if take.returncode != 0:
        print(take.stderr, file=sys.stderr)
        raise RuntimeError("takeover reopen failed")

    take2 = subprocess.run(
        [sys.executable, "-m", "gridscan_demo", "takeover",
         work_path, run_dir, "verify"],
        cwd=os.getcwd(), capture_output=True, text=True, check=False,
    )
    print(take2.stdout, end="")
    if take2.returncode != 0:
        print(take2.stderr, file=sys.stderr)
        raise RuntimeError("takeover verify failed")

    counter = CountingCard(FileCard(work_path))
    version, data, segment = gridscan.inspect(counter, "H", 17)
    assert set(data) == {9} and segment is None
    print(f"[parent] final inspect H17: edition={version}, all values 9, "
          f"segment=None, pages read={counter.reads}")
    print("[parent] OK: acknowledged rescan survived the kill; the later "
          "unacknowledged scan is wholly absent")


def main(argv):
    if len(argv) >= 2 and argv[1] == "worker":
        return worker(argv[2:])
    if len(argv) >= 2 and argv[1] == "takeover":
        return takeover(argv[2:])

    demo_root = os.path.join(os.getcwd(), "demo-runs")
    for name in ("release", "crash"):
        run_dir = os.path.join(demo_root, name)
        os.makedirs(run_dir, exist_ok=True)
        for entry in os.listdir(run_dir):
            os.remove(os.path.join(run_dir, entry))
        work_path = os.path.join(run_dir, "work.card")
        delivery_path = os.path.join(run_dir, "delivery.card")
        if name == "release":
            run_release(work_path, delivery_path, run_dir)
        else:
            run_crash(work_path, delivery_path, run_dir)
    section("演示完成")
    print("demo artifacts kept under:", demo_root)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
