"""Index existing audio paths for the next missions without reading or copying audio."""

import argparse
import csv
import io
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # shared modules in scripts/
from snapshot_sources import ROOT, atomic_write


def inventory(archive):
    catalog = io.StringIO(newline="")
    writer = csv.writer(catalog, delimiter="\t", lineterminator="\n")
    writer.writerow(("mission", "root", "relative_path", "bytes"))
    for mission in (11, 13, 17):
        root = archive / f"Apollo {mission}" / "Audio"
        if not root.is_dir():
            raise FileNotFoundError(root)
        count = 0
        for p in sorted(root.rglob("*")):
            if p.suffix.lower() in {".wav", ".aif", ".aiff", ".flac", ".mp3", ".m4a", ".ogg"} and p.is_file():
                writer.writerow((mission, str(root), p.relative_to(root).as_posix(), p.stat().st_size))
                count += 1
        print(f"Apollo {mission}: {count} recording paths")
    atomic_write(ROOT / "inputs/recording_paths.tsv", catalog.getvalue().encode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("N:/Projects/Apollo/Mission Data"))
    inventory(parser.parse_args().archive)
