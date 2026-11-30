"""Select mission reels on the Misc share and index them without copying media."""
import argparse
import csv
import io
import json
import re
import subprocess
import sys
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from snapshot_sources import ROOT, atomic_write, rows
sys.path.insert(0, str(ROOT.parent / "Apollo_15/scripts/00_common"))
from audio_sources import wav_layout

SHARE = Path(r"\\192.168.0.6\Misc\Projects\Apollo")
CATALOG = ROOT / "inputs/sg_runs/sources.tsv"


@lru_cache(maxsize=None)
def audio_info(path):
    size = path.stat().st_size
    if path.suffix.lower() != ".mp3":
        layout = wav_layout(path)
        frames = min(layout.frames, (size - layout.data_offset) // layout.block)
        return SimpleNamespace(format="WAV", samplerate=layout.rate, channels=layout.channels, frames=frames, size=size)
    # libsndfile can scan an entire VBR MP3 in tiny reads over SMB. The catalog only needs
    # its estimated length. The ASR runner counts the exact decoded samples before processing.
    result = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a:0",
                                      "-show_entries", "stream=sample_rate,channels,duration",
                                      "-of", "json", str(path)])
    stream, = json.loads(result)["streams"]
    rate = int(stream["sample_rate"])
    return SimpleNamespace(format="MP3", samplerate=rate, channels=stream["channels"],
                           frames=round(float(stream["duration"])*rate), size=size)

# Each mission contributes one selector: select(audio_root, add) calls add(reel, key, path, feed[, marker]).


def apollo_11(base, add):
    for reel in [f"{n}-AAA" for n in range(155, 189)] + ["313-AAA", "938-AAG", "550-AAG"]:
        path = base / "Internet Archive" / (reel + ".wav")
        if not path.exists():
            path = base / "mp3" / (reel + ".mp3")
        feed = "commentary_with_sg" if reel.endswith("AAA") and reel != "313-AAA" else "air_to_ground"
        add(reel, reel, path, "flight_and_sg" if reel == "550-AAG" else feed)


def apollo_13(base, add):
    base = base / "Internet Archive"
    for n in range(405, 430):
        reel = f"{n}-AAA"
        folder, = (base / "defluttered_denoised").glob(reel + "_16*")
        marker = folder / "markers.csv"
        target = Path("inputs/13/reel_markers") / (reel + ".tsv")
        if marker.is_file():
            content = marker.read_bytes()
            if not (ROOT / target).is_file() or (ROOT / target).read_bytes() != content:
                atomic_write(ROOT / target, content)
        for track in (3, 5):
            versions = list(folder.glob(f"*{reel}_TRACK-{track}_16.wav"))
            if versions:
                path, = versions
            else:
                path = base / reel / f"{reel}_TRACK-{track}.wav"
                if reel == "428-AAA" and track == 5 and path.stat().st_size == 0:
                    continue
            add(reel, f"{reel}-tr{track}", path, f"reconstruction_track_{track}",
                target.as_posix() if versions and marker.is_file() else None)
    add("795-AAB", "795-AAB", base / "795-AAB.wav", "flight_and_sg")


# 550-AAG in the Apollo 15 folder is a byte copy of the Apollo 11 release. 595 and 598 decode to the
# same audio as 594 and 597 (inputs/source_material/apollo15_pcm_signatures.tsv). The 590-592 mono
# transfers under alternates/ duplicate the stereo files kept here.
APOLLO_15_SKIP = {"550-AAG", "595-AAA", "598-AAA"}


def apollo_15(base, add):
    base = base / "Internet Archive"
    reels = [f"{n}-AAA" for n in range(540, 602)] + ["550-AAG"]
    for reel in sorted(set(reels) - APOLLO_15_SKIP):
        add(reel, reel, base / (reel + ".wav"), "commentary_with_sg")


def apollo_17(base, add):
    base = base / "Internet Archive"
    found = set()
    for path in sorted(base.glob("*.mp3")):
        match = re.match(r"(\d{3}-AAA)", path.name)
        if not match:
            continue
        reel = match[1]
        if reel in {"796-AAA", "803-AAA"} and "_unreversed" not in path.name:
            continue  # project timeline uses the explicitly named alternate
        key = reel
        if "prelaunch" in path.name:
            key += "-prelaunch"
        if reel == "772-AAA" and "technical" in path.name:
            key += "-technical"
        found.add(reel)
        add(reel, key, path, "technical_a2g" if "technical" in path.name else "commentary_with_sg")
    missing = {f"{n}-AAA" for n in range(765, 831) if n != 793} - found
    if missing:
        raise FileNotFoundError(f"Apollo 17 source reels missing from archive: {sorted(missing)}")


RECONSTRUCTIONS = {11: apollo_11, 13: apollo_13, 15: apollo_15, 17: apollo_17}
MATERIAL = ROOT / "inputs/source_material"
NON_FLIGHT = re.compile(r"pre.?flight|post.?flight|post.?mission|debrief|parade|awards ceremony|"
                        r"arrival at ellington|joint meeting of congress|parody|space\s*story|"
                        r"busdriver|arrivalatstands|pa-summary|pa-names|pa-countdown|NASA 222|"
                        r"T-5 with Glenn", re.I)


def archive_recordings(share, existing, index):
    """Select distinct playable releases, retaining tracks and preferring full-length transfers."""
    nara_rows = rows(MATERIAL / "nara_records.tsv")
    nara = {r["nara_local_id"].lower(): r["nara_title"] for r in nara_rows}
    nara_keys = {(r["mission"], r["key"]): r["nara_title"] for r in nara_rows if r["key"]}
    pcm = {(r["mission"], r["item"], r["file"]): r["pcm_md5"] for r in rows(MATERIAL / "same_duration_pcm_checks.tsv")}
    used = {entry[3] for entry in existing}
    ia15_reels = {entry[1] for entry in existing if entry[0] == 15}
    candidates = []
    digests = set()
    inventory = rows(MATERIAL / "audio_inventory.tsv")
    for r in rows(MATERIAL / "apollo17_supplements.tsv"):
        inventory.append(dict(r, archive="IA supplement", item="", payload="compressed",
                              status="downloaded", key=Path(r["file"]).stem, other_jsc_mission=""))
    for r in inventory:
        m, name, reel = r["mission"], r["file"], r["key"]
        if int(m) not in range(7, 18) or not r["path"] or r["other_jsc_mission"]:
            continue
        path = Path(r["path"])
        relative = path.relative_to(Path("N:/Projects/Apollo/Mission Data") / f"Apollo {m}" / "Audio")
        actual = share / "Mission Data" / f"Apollo {m}" / "Audio" / relative
        if "non-flight" in (p.lower() for p in relative.parts) or actual in used:
            continue
        if r["status"] in {"empty archive object", "catalog only"}:
            continue
        desc = index.get((f"Apollo {m}", reel or path.stem), {}).get("jsc_description", "")
        title = nara.get(r["item"].lower(), nara_keys.get((f"Apollo {m}", reel or path.stem), ""))
        if NON_FLIGHT.search(" ".join((name, desc, title))):
            continue
        if m == "15" and (reel in APOLLO_15_SKIP or (r["archive"] == "IA" and reel in ia15_reels)
                          or "alternates" in relative.parts or (r["archive"] == "NARA" and "-tr" in name)):
            continue  # existing NARA flight mixes and deduplicated IA releases
        if m == "13" and re.search(r"TRACK-\d", name, re.I):
            continue  # use the two historical programme tracks selected by the reconstruction
        if m == "17" and r["archive"] == "IA" and r["key"].endswith("-AAA"):
            continue  # the reconstruction selects playback direction and technical variants
        if m == "11" and re.fullmatch(r"(?:1(?:5[5-9]|[67]\d|8[0-8])-AAA|313-AAA|550-AAG|938-AAG)", reel):
            continue
        digest = pcm.get((m, r["item"], name)) or r.get("md5") or r.get("sha256")
        if digest and (m, digest) in digests:
            continue
        stem = re.sub(r"[^A-Za-z0-9_-]+", "-", path.stem).strip("-")
        key = "archive-" + stem
        if r["archive"] == "IA supplement":
            key += "-extended"
        feed = "NARA" if r["archive"] == "NARA" else "archive_audio"
        candidates.append((int(m), reel or stem, key, actual, feed))
        if digest:
            digests.add((m, digest))
    selected = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for entry, info in zip(candidates, pool.map(audio_info, (e[3] for e in candidates))):
            mission, _, key, path, _ = entry
            if info.frames <= 0 or info.samplerate <= 0:
                continue
            # Same-named WAV/MP3 transfers compete. Different tracks keep their identities.
            rank = (round(info.frames / info.samplerate), path.suffix.lower() == ".wav")
            if (mission, key) not in selected or rank > selected[mission, key][0]:
                selected[mission, key] = (rank, entry)
    return [entry for _, entry in selected.values()]


def prepare(share):
    plan = []
    index = {(r["mission"], r["key"] or r["jsc_file"]): r for r in rows(MATERIAL / "jsc_tapes.tsv")}

    def record(entry):
        mission, reel, key, path, feed, *markers = entry
        root = share / "Mission Data" / f"Apollo {mission}" / "Audio"
        info = audio_info(path)
        jsc = index.get((f"Apollo {mission}", reel), {})
        return dict(mission=mission, key=f"sg{mission}/{key}", reel=reel, feed=feed,
                            relative_path=path.relative_to(root).as_posix(), format=info.format,
                            sample_rate=info.samplerate, channels=info.channels, header_frames=info.frames,
                            size=info.size, jsc_description=jsc.get("jsc_description", ""),
                            jsc_met_start=jsc.get("jsc_met_start", ""), jsc_met_end=jsc.get("jsc_met_end", ""),
                            marker_file=(markers[0] if markers else "") or "")

    for mission, select in RECONSTRUCTIONS.items():
        print(f"Reading Apollo {mission} reconstruction metadata", flush=True)
        select(share / "Mission Data" / f"Apollo {mission}" / "Audio", lambda *args: plan.append((mission, *args)))
    print("Reading the flight archive inventory", flush=True)
    plan.extend(archive_recordings(share, plan, index))
    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(record, plan))
    records.sort(key=lambda r: (r["mission"], r["key"]))
    if {r["mission"] for r in records} != set(range(7, 18)):
        raise ValueError("Expected playable sources for every crewed Apollo flight")
    if len({r["key"] for r in records}) != len(records):
        raise ValueError("Duplicate source key")
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(records[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    atomic_write(CATALOG, buf.getvalue().encode())
    for m in range(7, 18):
        part = [r for r in records if r["mission"] == m]
        print(f"Apollo {m}: {len(part)} sources, {sum(r['header_frames']/r['sample_rate'] for r in part)/3600:.2f} source hours")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", type=Path, default=SHARE)
    prepare(parser.parse_args().share)
