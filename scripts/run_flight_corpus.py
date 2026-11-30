"""Resume all crewed-flight reels, correct completed Whisper transcripts and publish training data."""
import argparse
import subprocess
import sys
import time

from flight_corpus import FLIGHT_END
from historical_sources import covered_missions
from run_sg import RUN, CATALOG
from snapshot_sources import ROOT, rows


def process_queue(cmd, store, missions, hgx_workers, direct_archive=False):
    queue_lock = store.evidence / "sg-queue.lock"
    with (RUN / "flight-whisper.log").open("a", encoding="utf-8") as asr_log, (
            RUN / "flight-hgx.log").open("a", encoding="utf-8") as hgx_log:
        asr_cmd = [*cmd, "run_sg.py", "run"]
        for m in sorted(missions, key=int):
            asr_cmd.extend(["--mission", m])
        if direct_archive:
            asr_cmd.append("--direct-archive")
        asr = subprocess.Popen(asr_cmd, cwd=ROOT / "scripts", stdout=asr_log, stderr=subprocess.STDOUT)
        while asr.poll() is None and not queue_lock.exists():
            time.sleep(1)

        def start_hgx():
            return subprocess.Popen([*cmd, "sg_hgx.py", "--workers", str(hgx_workers)], cwd=ROOT / "scripts",
                                    stdout=hgx_log, stderr=subprocess.STDOUT)

        hgx = start_hgx()
        published_at_export = 0
        retry_delay = 15
        while asr.poll() is None:
            counts = [sum(1 for _ in (RUN / "hgx-historical" / m).glob("*/*/report.json")) for m in missions]
            if all(counts) and sum(counts) >= published_at_export + 50:
                print(f"Building the training export from {sum(counts)} mission reels and verified NARA mixes.", flush=True)
                result = subprocess.run([*cmd, "build_flight_training.py"], cwd=ROOT / "scripts")
                if result.returncode == 0:
                    published_at_export = sum(counts)
            if hgx.poll() not in (None, 0):
                print(f"HGX exited with status {hgx.returncode}. Resuming in {retry_delay}s.", flush=True)
                time.sleep(retry_delay)
                if asr.poll() is not None or store.stop_requested():
                    break
                hgx = start_hgx()
                retry_delay = min(300, retry_delay * 2)
            time.sleep(15)
        status = asr.wait()
        hgx_status = hgx.wait()
    if store.stop_requested():
        raise SystemExit("Whisper stopped on request. Resume with this command.")
    if not status and hgx_status:
        subprocess.run([*cmd, "sg_hgx.py", "--workers", str(hgx_workers)], cwd=ROOT / "scripts", check=True)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct-archive", action="store_true", help="Resume with the previous direct archive reader")
    parser.add_argument("--hgx-workers", type=int, choices=range(1, 49), default=3,
                        metavar="1-48", help="Maximum concurrent HGX recordings (default: 3)")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT.parent / "Apollo_15/scripts/00_common"))
    from mission_store import Store, pid_alive, read_json

    missions = {r["mission"] for r in rows(CATALOG)}
    if missions != set(FLIGHT_END):
        raise ValueError("Run prepare_sg_sources.py to inventory the eleven crewed missions first")
    missions = covered_missions(missions)
    if not missions:
        raise SystemExit("No historical speech passages are available for matching.")
    store = Store(RUN / "timings", RUN / "evidence")
    queue_lock = store.evidence / "sg-queue.lock"
    cmd = [sys.executable, "-Bu"]
    with store.lock("flight-corpus"):
        while queue_lock.exists():
            try:
                if not pid_alive(read_json(queue_lock)["pid"]):
                    break
            except FileNotFoundError:
                break
            print("Waiting for the current Whisper queue.", flush=True)
            time.sleep(15)
        for attempt in range(3):
            if process_queue(cmd, store, missions, args.hgx_workers, args.direct_archive) == 0:
                break
            print(f"Whisper pass {attempt+1} ended with incomplete recordings.", flush=True)
        else:
            raise SystemExit(f"Remaining sources are listed in {RUN / 'flight-whisper.log'}.")
        subprocess.run([*cmd, "sg_hgx.py", "--verify"], cwd=ROOT / "scripts", check=True)
        subprocess.run([*cmd, "build_flight_training.py"], cwd=ROOT / "scripts", check=True)


if __name__ == "__main__":
    main()
