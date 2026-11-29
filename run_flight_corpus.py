"""Resume all crewed-flight reels, correct completed Whisper transcripts and publish training data."""
import subprocess
import sys
import time

from flight_corpus import FLIGHT_END
from run_sg import RUN, CATALOG
from snapshot_sources import ROOT, rows


def process_queue(cmd, store, missions):
    queue_lock = store.evidence / "sg-queue.lock"
    with (RUN / "flight-whisper.log").open("a", encoding="utf-8") as asr_log, (
            RUN / "flight-hgx.log").open("a", encoding="utf-8") as hgx_log:
        asr = subprocess.Popen([*cmd, "run_sg.py", "run"], cwd=ROOT, stdout=asr_log, stderr=subprocess.STDOUT)
        while asr.poll() is None and not queue_lock.exists():
            time.sleep(1)

        def start_hgx():
            return subprocess.Popen([*cmd, "sg_hgx.py", "--workers", "3"], cwd=ROOT,
                                    stdout=hgx_log, stderr=subprocess.STDOUT)

        hgx = start_hgx()
        published_at_export = 0
        retry_delay = 15
        while asr.poll() is None:
            counts = [sum(1 for _ in (RUN / "hgx-drift" / m).glob("*/*/report.json")) for m in missions]
            if all(counts) and sum(counts) >= published_at_export + 50:
                print(f"Building the training export from {sum(counts)} mission reels and verified NARA mixes.", flush=True)
                result = subprocess.run([*cmd, "build_flight_training.py"], cwd=ROOT)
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
        subprocess.run([*cmd, "sg_hgx.py", "--workers", "3"], cwd=ROOT, check=True)
    return status


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    sys.path.insert(0, str(ROOT.parent / "Apollo_15/scripts/00_common"))
    from mission_store import Store, pid_alive, read_json

    missions = {r["mission"] for r in rows(CATALOG)}
    if missions != set(FLIGHT_END):
        raise ValueError("Run prepare_sg_sources.py to inventory the eleven crewed missions first")
    for m in missions:
        folder = ROOT / "inputs" / m
        if not (list(folder.glob("*utterances.csv")) or (folder / "flight_journal.tsv").is_file()
                or (folder / "scraped_data/utterance_events.tsv").is_file()):
            raise FileNotFoundError(f"Missing correction references for Apollo {m}")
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
            if process_queue(cmd, store, missions) == 0:
                break
            print(f"Whisper pass {attempt+1} ended with incomplete recordings.", flush=True)
        else:
            raise SystemExit(f"Remaining sources are listed in {RUN / 'flight-whisper.log'}.")
        subprocess.run([*cmd, "sg_hgx.py", "--verify"], cwd=ROOT, check=True)
        subprocess.run([*cmd, "build_flight_training.py"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
