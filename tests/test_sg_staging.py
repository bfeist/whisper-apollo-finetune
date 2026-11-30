"""Isolated WAV/MP3 regression checks. Use the Apollo engine interpreter."""
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_sg
from sg_staging import Stage, Stopped

sys.path.insert(0, str(run_sg.ROOT.parent / "Apollo_15/scripts"))
from _bootstrap import install
install()
from audio_sources import HashCache
from mission_asr import Settings, chunk_specs, prepare
import mission_asr
import mission_align
import transcribe_run


class StagingTests(unittest.TestCase):
    def test_byte_and_slot_backpressure(self):
        with tempfile.TemporaryDirectory() as temp:
            stage = Stage(temp, lambda: False, capacity=16, reserve=0)
            stage.acquire(16)
            with ThreadPoolExecutor(max_workers=1) as pool:
                waiting = pool.submit(stage.acquire, 1)
                with self.assertRaises(TimeoutError):
                    waiting.result(0.05)
                stage.release(16)
                waiting.result(2)
                for _ in range(11):
                    stage.acquire(1)
                waiting = pool.submit(stage.acquire, 1)
                with self.assertRaises(TimeoutError):
                    waiting.result(0.05)
                stage.halt.set()
                with self.assertRaises(Stopped):
                    waiting.result(2)

    def test_copy_failure_stop_budget_and_owned_cleanup(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "fixture.wav"
            source.write_bytes(b"abcd")
            stage = Stage(root / "scratch", lambda: False, capacity=4, reserve=0)
            stage.open()
            keep = stage.folder / "unrelated.wav"
            keep.touch()
            with self.assertRaisesRegex(ValueError, "checksum"):
                stage.copy(source, source.stat(), "wrong")
            stage.halt.set()
            with self.assertRaises(Stopped):
                stage.copy(source, source.stat(), None)
            stage.halt.clear()
            with self.assertRaises(ValueError):
                stage.acquire(5)
            stage.reserve = 2**60
            with self.assertRaises(OSError):
                stage.acquire(4)
            staged, _, _ = stage.copy(source, source.stat(), None)
            self.assertEqual(source.read_bytes(), staged.read_bytes())
            stage.open()
            self.assertEqual(set(p.name for p in stage.folder.iterdir()), {keep.name, ".sg-staging-owner"})

    def test_whisper_entry_point_source_receipts_and_one_archive_reader(self):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            root = Path(temp)
            share = root / "archive"
            media = share / "Mission Data/Apollo 15/Audio"
            media.mkdir(parents=True)
            wav, mp3 = media / "a.wav", media / "b.mp3"
            with wave.open(str(wav), "wb") as out:
                out.setparams((1, 2, 16000, 0, "NONE", ""))
                out.writeframes(bytes(range(256)) * 1000)
            subprocess.run(["ffmpeg","-v","error","-i",str(wav),str(mp3)], check=True)
            rows = [dict(key="sg15/"+p.stem, mission="15", relative_path=p.name, size=p.stat().st_size,
                         feed="test", sample_rate=16000, channels=1) for p in (wav, mp3)]
            catalog = root / "sources.tsv"
            with catalog.open("w", newline="") as out:
                writer = csv.DictWriter(out, rows[0].keys(), delimiter="\t")
                writer.writeheader()
                writer.writerows(rows)
            settings = Settings()
            expected = {}
            for row in rows:
                source = run_sg.source_from(row, share, HashCache(None))
                spec, = chunk_specs(source, settings)
                item = prepare(spec, settings, detector=lambda *_: [])
                expected[source.key] = source.to_json(), item.owned_sha256

            # Observe file opens at the Python audit boundary and all decoder subprocess inputs.
            opens = []
            enabled = True
            def audit(event, args):
                if not enabled:
                    return
                if event == "open" and isinstance(args[0], str) and Path(args[0]) in (wav, mp3):
                    opens.append((Path(args[0]).name, threading.current_thread().name))
                if event == "subprocess.Popen" and any(str(p) in str(args[1]) for p in (wav, mp3)):
                    opens.append(("archive decoder", threading.current_thread().name))
            sys.addaudithook(audit)
            run = root / "run"
            real_run = transcribe_run.run
            def exercise(*args, **kwargs):
                return real_run(*args, **kwargs, detector=lambda *_: [])
            stack.enter_context(patch.object(run_sg, "RUN", run))
            stack.enter_context(patch.object(run_sg, "CATALOG", catalog))
            stack.enter_context(patch("sg_staging.Stage", lambda folder, stop: Stage(folder, stop, reserve=0)))
            stack.enter_context(patch.object(mission_asr, "WhisperRecognizer", lambda _: lambda *_: []))
            stack.enter_context(patch.object(mission_align, "Aligner", object))
            stack.enter_context(patch.object(transcribe_run, "run", exercise))
            args = Namespace(share=share, mission=None, pilot_only=False, direct_archive=False)
            try:
                run_sg.run(args)
                self.assertEqual(sorted(p for p, _ in opens), ["a.wav", "b.mp3"])
                self.assertEqual({t for _, t in opens}, {"archive-reader_0"})
                registered = list(run.glob("timings/*/sources/*/*/*/source.json"))
                self.assertEqual(len(registered), 2)
                for path in registered:
                    src = json.loads(path.read_bytes())["source"]
                    metadata, digest = expected[src["key"]]
                    self.assertEqual(src, metadata)
                    receipt, = path.parent.glob("chunks/*/chunk.json")
                    saved = json.loads(receipt.read_bytes())
                    self.assertEqual(saved["identity_id"], metadata["identity_id"])
                    self.assertEqual(saved["owned_sha256"], digest)
                for path in run.glob("evidence/sessions/*/sources.json"):
                    for src in json.loads(path.read_bytes())["sources"]:
                        self.assertEqual(src, expected[src["key"]][0])
                opens.clear()
                run_sg.run(args)
                self.assertEqual(opens, [])
            finally:
                enabled = False


if __name__ == "__main__":
    unittest.main()
