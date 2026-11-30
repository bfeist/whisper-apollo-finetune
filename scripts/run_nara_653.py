"""Transcribe the original Apollo 15 NARA 653-AAA track 3 without respeeding."""
import sys

from run_sg import exact_mp3_frames
from snapshot_sources import ROOT

STORE = ROOT / "runs/sg/nara-653-timings"
REEL = "653-AAA"


def run():
    sys.path.insert(0, str(ROOT.parent / "Apollo_15/scripts"))
    from _bootstrap import install
    install()
    import soundfile as sf
    from audio_sources import HashCache, Source
    from mission_align import is_aligned
    from mission_asr import Settings
    from mission_store import Store
    from nara_sources import NARA_ROOT
    from transcribe_cli import CUDA_DIRS, add_cuda
    import transcribe_run

    tape = f"255-PAOa-{REEL}"
    path = NARA_ROOT / tape / "255-paoa-653-aaa-tr3.mp3"
    store = Store(STORE, STORE / "evidence")
    with store.lock("nara-653"):
        cache = HashCache(store.evidence / "hash_cache.json")
        digest = cache.get(path)
        frames = exact_mp3_frames(path, cache, digest)
        cache.save()
        stat, info = path.stat(), sf.info(path)
        if info.channels != 1:
            raise ValueError(f"Expected a mono NARA track: {path}")
        source = Source(
            key=f"sg_nara/{REEL}", collection="sg_nara_original",
            relpath=f"{tape}/{path.name}", path=str(path.resolve()),
            sample_rate=info.samplerate, frames=frames, source_channels=info.channels,
            mix="single_channel", container="mp3", sample_format="FFmpeg decoded float32",
            content_sha256=digest, hash_origin="computed", size=stat.st_size, mtime_ns=stat.st_mtime_ns,
            tape=tape, label=f"NARA flight tape {REEL} original track 3",
        )
        handles = add_cuda(CUDA_DIRS)
        settings = Settings(batch_size=8)
        for _ in range(2):
            transcribe_run.run(store, settings, [source], group_hours=1.0, prep_workers=2,
                               scope={"source_keys": [source.key]}, log=lambda s: print(s, flush=True))
            missing, present = transcribe_run.plan(store, settings, [source], None, verify=True)
            if not missing and all(is_aligned(receipt) for _, receipt in present):
                print("NARA 653-AAA Whisper and alignment receipts verified.", flush=True)
                return
        raise SystemExit("NARA 653-AAA has incomplete chunks.")


if __name__ == "__main__":
    run()
