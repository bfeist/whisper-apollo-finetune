"""Build Apollo 15 Whisper manifests from complete, reference-supported ASR segments."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import gzip
import hashlib
import json
from pathlib import Path
import re

from snapshot_sources import INPUTS, ROOT, atomic_write, rows
from training_data import validate_wav, wav_root

BASE = INPUTS / "15"
OUTPUT = ROOT / "dataset"
NARA_RESULTS = ROOT / "runs/sg/hgx-nara"
WORD = re.compile(r"[+-]?\d+(?:[.,]\d+)*[a-zA-Z]*|[a-zA-Z]+[a-zA-Z0-9]*(?:['’][a-zA-Z]+)*")
SENSITIVE = set("zero oh one two three four five six seven eight nine ten hundred thousand million "
                "no not never go abort plus minus negative affirmative".split())
HGX_PROTOCOL = "apollo-word-edit-v1"


def tokens(s):
    return [m.group().lower().replace("’", "'") for m in WORD.finditer(s)]


def clean_reference(s):
    # Only strip the well-defined journal pause direction. Other markup is ambiguous.
    s = re.sub(r"\((?:long |short )?pause\)", "", s, flags=re.I).strip()
    if not s or re.search(r"[\[\](){}<>_]|\.\.\.|\bgarbl(?:e|ed)\b", s, re.I):
        return ""
    return s


def references(event, journals, human):
    chosen = human.get(event["event_id"])
    if chosen:
        reading = clean_reference(chosen.get(chosen["resolved"], ""))
        return {"human": reading} if reading else {}
    ref = {"printed": event["printed_text"]}
    for name, catalog in journals.items():
        ref[name] = catalog.get(event[f"{name}_key"], "")
    return {name: text for name, raw in ref.items() if (text := clean_reference(raw))}


def assess(asr, ref):
    original = tokens(asr)
    if len(original) < 3:
        return "short_text", None
    ref = {name: matching_excerpt(original, text) for name, text in ref.items()}
    equal = [name for name, text in ref.items() if tokens(text) == original]
    proposals = {}
    for name, text in ref.items():
        target = list(WORD.finditer(text))
        words = tokens(text)
        if abs(len(original) - len(words)) > 1:
            continue
        diff = [(a, b, c, d) for op, a, b, c, d in
                SequenceMatcher(None, original, words, autojunk=False).get_opcodes() if op != "equal"]
        if len(diff) != 1:
            continue
        a, b, c, d = diff[0]
        # Single replacement with stable word positions and substantial surrounding agreement.
        if b - a != 1 or d - c != 1 or len(original) < 5:
            continue
        proposals[words[c]] = (a, target[c].group(), name)
    if equal:
        # A human's explicit decision takes precedence. Otherwise two distinct complete
        # readings of comparable length route the disagreement away from exact acceptance.
        conflicts = [name for name, text in ref.items() if name not in equal and
                     abs(len(tokens(text)) - len(original)) <= 1]
        if not conflicts:
            name = next(n for n in ("human", "alsj", "afj", "printed") if n in equal)
            return "reference_match", {"text": ref[name], "reference": name}
    if len(proposals) != 1 or "human" in ref:
        return "unresolved_wording", None
    index, replacement, name = next(iter(proposals.values()))
    old = list(WORD.finditer(asr))[index]
    changed = [old.group().lower(), replacement.lower()]
    if any(x in SENSITIVE or any(c.isdigit() for c in x) or x.endswith("n't") for x in changed):
        return "sensitive_wording", None
    original_source = next((n for n in ("alsj", "afj", "printed") if n in equal), None)
    return "hgx_candidate", {"old": old.group(), "replacement": replacement, "word_index": index,
                             "reference": name, "edited": asr[:old.start()] + replacement + asr[old.end():],
                             "keep_text": ref[original_source] if original_source else asr,
                             "keep_reference": original_source or "asr"}


def matching_excerpt(original, text):
    """Use the exact source surface for a complete ASR segment inside a longer reading."""
    words = list(WORD.finditer(text))
    if len(original) < 6 or len(words) <= len(original):
        return text
    forms = tokens(text)
    indices = [i for i, word in enumerate(forms) if word == original[0] and
               forms[i:i+len(original)] == original]
    if len(indices) != 1:
        return text
    i = indices[0]
    return text[words[i].start():words[i + len(original) - 1].end()]


def clock_matches(segments, occupied, reel, clock, timed_events, event_times, reading_cache):
    """Recover additional uniquely matching complete segments around measured reel time."""
    if clock["sha256"] != reel["sha256"]:
        raise ValueError(f"Drift map and WAV differ: {reel['reel']}")
    if clock["status"] != "fitted":
        return
    for i, segment in enumerate(segments):
        if i in occupied or len(tokens(segment["text"])) < 6:
            continue
        sec = segment["sf"] / int(reel["sample_rate"])
        pieces = [p for p in clock["segments"] if p["first_anchor_s"] is not None and
                  p["last_anchor_s"] is not None and p["first_anchor_s"] <= sec <= p["last_anchor_s"]]
        if len(pieces) != 1 or pieces[0]["constant_s"] is None:
            continue
        ratio = sec / clock["drift_scale_s"]
        drift = sum(c * ratio**j for j, c in enumerate(clock["drift_coefficients_s"], start=1))
        get = sec + drift + pieces[0]["constant_s"]
        lo, hi = bisect_left(event_times, get - 20), bisect_right(event_times, get + 20)
        matches = []
        for ev in timed_events[lo:hi]:
            state, evidence = assess(segment["text"], reading_cache[ev["event_id"]])
            if state == "reference_match":
                matches.append(ev)
        if len(matches) == 1:
            ev = matches[0]
            yield i, {"anchor_id": f"{reel['reel']}-clock-{segment['location'].replace('/', '-')}",
                      "event_id": ev["event_id"], "get_seconds": ev["get_seconds"], "join": "clock_and_text"}


def split_for(get):
    # Whole mission-time blocks across all reels, with a three-minute exclusion on either side.
    boundaries = (104, 120, 144, 160)
    if any(abs(get - hour * 3600) <= 180 for hour in boundaries):
        return None
    if 104 * 3600 < get < 120 * 3600:
        return "validation"
    if 144 * 3600 < get < 160 * 3600:
        return "test"
    return "train"


def read_segments(reel, inventory):
    base = BASE / "timing" / reel["asr_settings_id"] / reel["reel"] / reel["asr_identity_id"]
    ident = json.loads((base / "source.json").read_bytes())["identity"]
    if ident["content_sha256"] != reel["sha256"] or ident["frames"] != int(reel["frames"]):
        raise ValueError(f"Source identity mismatch: {base}")
    segments = []
    paths = sorted(p for p in inventory[reel["reel"]] if p.parent.parent.parent == base)
    if not paths:
        raise ValueError(f"No published timing chunks: {base}")
    for receipt_path in paths:
        receipt = json.loads(receipt_path.read_bytes())
        data = receipt_path.with_name("segments.jsonl.gz").read_bytes()
        if (receipt["status"] != "complete" or receipt["identity_id"] != reel["asr_identity_id"] or
                receipt["settings_id"] != reel["asr_settings_id"] or
                hashlib.sha256(data).hexdigest() != receipt["segments_sha256"]):
            raise ValueError(f"Timing receipt mismatch: {receipt_path}")
        for n, line in enumerate(gzip.decompress(data).splitlines()):
            s = json.loads(line)
            s["location"] = f"{receipt_path.parent.name}/{n}"
            segments.append(s)
    return sorted(segments, key=lambda s: (s["sf"], s["ef"], s["location"]))


def locate(anchor, segments, starts, rate):
    point = float(anchor["source_s"]) * rate
    # Older timing anchors can predate the CTC pass. Require text and proximity,
    # and discard ties. The anchor's recorded end is only the end of one word.
    a, b = bisect_left(starts, point - 35 * rate), bisect_right(starts, point + 3 * rate)
    excerpt = " " + " ".join(tokens(anchor["asr_text"])) + " "
    found = [i for i in range(a, b) if segments[i]["ef"] >= point - 3 * rate and
             excerpt in " " + " ".join(tokens(segments[i]["text"])) + " "]
    return found[0] if len(found) == 1 else None


def audio_range(s, previous_end, following_start, reel):
    rate, frames = int(reel["sample_rate"]), int(reel["frames"])
    words = s["words"]
    if set(s["flags"]) != {"aligned"} or not words or any(w["flags"] for w in words):
        return None
    if any(w["sf"] >= w["ef"] for w in words) or any(
        right["sf"] < left["sf"] for left, right in zip(words, words[1:])
    ):
        return None
    first, last = min(w["sf"] for w in words), max(w["ef"] for w in words)
    if not (0 <= previous_end <= first < last <= following_start <= frames):
        return None
    # Divide a short gap at its midpoint so adjacent examples cannot share samples.
    pad = round(0.20 * rate)
    start = max(first - pad, (previous_end + first + 1) // 2)
    end = min(last + pad, (last + following_start) // 2)
    if not 0.35 * rate <= end - start <= 30 * rate:
        return None
    return start, end


def fingerprint(payload):
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def jsonl(records):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records).encode("utf-8")


def nara_reports(directory):
    summary = json.loads((directory / "verification.json").read_bytes())
    if summary["verified_recordings"] != len(summary["sources"]):
        raise ValueError("NARA verification and source counts disagree")
    for reel, entry in summary["sources"].items():
        path = directory / entry["report"]
        timing = Path(entry["source_json"])
        source = json.loads(timing.read_bytes())["source"]
        report = json.loads(path.read_bytes())
        if (source["key"] != f"sg_nara/{reel}" or report["source"] != source["key"]
                or report["identity"] != source["identity_id"] or report["counts"] != entry["counts"]
                or source["content_sha256"] != report["source_sha256"]):
            raise ValueError(f"NARA report and source disagree for {reel}")
        yield reel, timing, path, source, report


def replacement_originals(segments, timing):
    replacements = defaultdict(list)
    for segment in segments:
        if segment["review"]["status"] == "hgx_replace":
            _, chunk, index = segment["id"].rsplit("/", 2)
            replacements[int(chunk)].append((int(index), segment["id"]))
    originals = {}
    for chunk, entries in replacements.items():
        raw_path = timing / "chunks" / f"c{chunk:05d}"
        receipt = json.loads((raw_path / "chunk.json").read_bytes())
        raw = (raw_path / "segments.jsonl.gz").read_bytes()
        if hashlib.sha256(raw).hexdigest() != receipt["segments_sha256"]:
            raise ValueError(f"Whisper receipt and transcript disagree at {raw_path}")
        lines = gzip.decompress(raw).splitlines()
        originals.update((segment_id, json.loads(lines[index])["text"]) for index, segment_id in entries)
    return originals


def nara_labels(directory, reading_cache, seen, excluded):
    # Same event IDs and GET splits as the existing Internet Archive manifests.
    for reel, timing, path, source, report in nara_reports(directory):
        data = path.with_name("segments.jsonl.gz").read_bytes()
        if hashlib.sha256(data).hexdigest() != report["sha256"]:
            raise ValueError(f"NARA transcript checksum mismatch for {reel}")
        segments = [json.loads(line) for line in gzip.decompress(data).splitlines()]
        originals = replacement_originals(segments, timing.parent)
        previous_end = 0
        for i, segment in enumerate(segments):
            following = segments[i + 1]["sf"] if i + 1 < len(segments) else source["frames"]
            interval = audio_range(segment, previous_end, following, source)
            previous_end = max(previous_end, segment["ef"])
            review = segment["review"]
            status = review["status"]
            if status not in {"reference_match", "hgx_replace", "hgx_keep"}:
                continue
            event, clip_id = review["event_id"], segment["id"]
            split = split_for(review["get"])
            text = review.get("reference_text", segment["text"]).strip()
            reference = review["reference"]
            if status == "hgx_keep":
                # Confirm the original words against an alternate edition before exporting a keep.
                reference = None
                asr_words = tokens(text)
                for name, reading in reading_cache[event].items():
                    excerpt = matching_excerpt(asr_words, reading)
                    if tokens(excerpt) == asr_words:
                        reference, text = name, excerpt
                        break
            reason = None
            if reference is None:
                reason = "nara_keep_without_exact_reference"
            elif interval is None:
                reason = "audio_bounds_or_timing_flags"
            elif split is None:
                reason = "split_guard"
            elif event in seen:
                reason = "duplicate_event"
            if reason:
                excluded.append({"anchor_id": clip_id, "event_id": event, "reason": reason, "collection": "NARA"})
                continue
            seen.add(event)
            _, chunk, index = clip_id.rsplit("/", 2)
            yield {"id": clip_id, "mission": 15, "event_id": event, "speaker": review["speaker"],
                   "get_seconds": review["get"], "split": split, "reel": reel, "audio_file": source["path"],
                   "source_sha256": source["content_sha256"], "source_frames": source["frames"],
                   "sample_rate": source["sample_rate"], "channels": source["source_channels"],
                   "container": source["container"], "source_size": source["size"], "collection": "NARA",
                   "mix": "mean", "start_frame": interval[0], "end_frame": interval[1],
                   "asr_text": originals.get(clip_id, segment["text"]).strip(),
                   "segment": f"c{int(chunk):05d}/{index}", "asr_identity": report["identity"],
                   "asr_settings": timing.parents[4].name, "join": "nara_clock_and_text",
                   "label_method": status, "reference": reference, "text": text}


def build(out, nara_dir=None):
    if (out / "train.jsonl").exists() or out.resolve() in {OUTPUT.resolve(), (ROOT / "dataset/candidates").resolve(), (ROOT / "dataset/flight").resolve()}:
        raise ValueError("Choose a new directory for historical reconstruction. Use build_candidates.py for review.")
    snapshot = json.loads((INPUTS / "snapshot.json").read_bytes())
    receipts = defaultdict(list)
    for file in snapshot:
        path = INPUTS / file["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != file["sha256"]:
            raise ValueError(f"Snapshot changed: {path}")
        if path.name == "chunk.json":
            receipts[path.parents[3].name].append(path)

    events = {r["event_id"]: r for r in rows(BASE / "scraped_data/utterance_events.tsv")}
    journals = {name: {r["block_key"]: r["text"] for r in rows(BASE / f"scraped_data/journal_{name}.tsv")}
                for name in ("alsj", "afj")}
    wording = rows(BASE / "review/wording.tsv")
    human = {r["event_id"]: r for r in wording if r["status"] == "human"}
    grouped_human = {ev for r in human.values() if r["group_events"] for ev in r["group_events"].split(";")}
    reading_cache = {key: references(ev, journals, human) for key, ev in events.items() if ev["type"] == "T"}
    timed_events = sorted((ev for ev in events.values() if ev["type"] == "T" and ev["get_seconds"]
                           and ev["get_basis"] != "inherited"), key=lambda ev: int(ev["get_seconds"]))
    event_times = [int(ev["get_seconds"]) for ev in timed_events]
    drift = json.loads((BASE / "sg/sg_drift_maps.json").read_bytes())
    if drift["anchors_sha256"] != hashlib.sha256((BASE / "sg/sg_anchors.tsv").read_bytes()).hexdigest():
        raise ValueError("Drift map belongs to a different set of anchors")
    clocks = {r["reel"]: r for r in drift["reels"]}
    anchors = defaultdict(list)
    for a in rows(BASE / "sg/sg_anchors.tsv"):
        anchors[a["reel"]].append(a)
    seen, held, accepted, pending = set(), [], [], []
    def hold(a, reason):
        held.append({"anchor_id": a["anchor_id"], "event_id": a["event_id"], "reason": reason})

    for r in rows(BASE / "sg_reels.tsv"):
        name, rate, frames = r["reel"], int(r["sample_rate"]), int(r["frames"])
        validate_wav(wav_root() / r["file"], r)
        segments = read_segments(r, receipts)
        starts = [s["sf"] for s in segments]
        previous, max_end = [], 0
        for s in segments:
            previous.append(max_end)
            max_end = max(max_end, s["ef"])
        linked = defaultdict(list)
        for a in anchors[name]:
            if a["status"] != "ok":
                hold(a, "timing_" + a["status"])
                continue
            i = locate(a, segments, starts, rate)
            if i is None:
                hold(a, "no_unique_full_segment")
            else:
                linked[i].append(a)
        # Preserve the original anchor decisions; the supplementary pass only mines new events.
        old_events = {a["event_id"] for a in anchors[name]}
        for i, a in clock_matches(segments, linked, r, clocks[name], timed_events, event_times, reading_cache):
            if a["event_id"] not in old_events:
                linked[i].append(a)
        for i, aa in sorted(linked.items()):
            if len(aa) > 1:
                for a in aa:
                    hold(a, "multiple_events_in_segment")
                continue
            a, s = aa[0], segments[i]
            ev = events[a["event_id"]]
            if ev["type"] != "T" or ev["event_id"] in grouped_human:
                hold(a, "non_technical_or_group_review")
                continue
            interval = audio_range(s, previous[i], starts[i+1] if i+1 < len(starts) else frames, r)
            if interval is None:
                hold(a, "audio_bounds_or_timing_flags")
                continue
            split = split_for(int(a["get_seconds"]))
            if split is None:
                hold(a, "split_guard")
                continue
            if ev["event_id"] in seen:
                hold(a, "duplicate_event")
                continue
            ref = reading_cache[ev["event_id"]]
            asr = s["text"].strip()
            state, edit = assess(asr, ref)
            if edit is None:
                hold(a, state)
                continue
            row = {"id": a["anchor_id"], "mission": 15, "event_id": ev["event_id"], "speaker": ev["who"],
                   "get_seconds": int(a["get_seconds"]), "split": split, "reel": name, "audio_file": r["file"],
                   "source_sha256": r["sha256"], "source_frames": frames, "sample_rate": rate,
                   "channels": int(r["channels"]), "mix": "mean", "start_frame": interval[0], "end_frame": interval[1],
                   "asr_text": asr, "segment": s["location"], "asr_identity": r["asr_identity_id"],
                   "asr_settings": r["asr_settings_id"], "journal_ids": [ev[k] for k in ("afj_key","alsj_key") if ev[k]],
                   "join": a.get("join", "timing_anchor"), "label_method": state}
            seen.add(ev["event_id"])
            if state == "reference_match":
                accepted.append({**row, **edit})
            else:
                item = {**row, "readings": ref, "proposal": edit,
                        "previous_asr": segments[i - 1]["text"].strip() if i else "",
                        "following_asr": segments[i + 1]["text"].strip() if i + 1 < len(segments) else ""}
                item["decision_key"] = fingerprint([HGX_PROTOCOL, item])
                pending.append(item)
    decisions = {}
    for path in (out / "hgx_decisions").glob("*.json"):
        d = json.loads(path.read_bytes())
        if path.stem != d["decision_key"]:
            raise ValueError(f"HGX cache key mismatch: {path}")
        decisions[d["decision_key"]] = d
    for item in pending:
        d = decisions.get(item["decision_key"])
        if not d or d["choice"] == "abstain":
            continue
        if d["choice"] not in {"replace", "keep"} or d["backend"] != "hgx" or d["protocol"] != HGX_PROTOCOL:
            raise ValueError("Invalid cached HGX decision")
        row = {k: v for k, v in item.items() if k not in {"readings", "proposal", "previous_asr", "following_asr"}}
        replace = d["choice"] == "replace"
        accepted.append({**row, "text": item["proposal"]["edited" if replace else "keep_text"],
                         "reference": item["proposal"]["reference" if replace else "keep_reference"],
                         "label_method": "hgx_" + d["choice"],
                         "model": d["model"]})
    if nara_dir is not None:
        eligible_events = {row["event_id"] for row in accepted}
        accepted.extend(nara_labels(nara_dir, reading_cache, eligible_events, held))
    outputs = {}
    stats = {}
    for split in ("train", "validation", "test"):
        clips = sorted((x for x in accepted if x["split"] == split), key=lambda x: (x["get_seconds"], x["id"]))
        outputs[split + ".jsonl"] = jsonl(clips)
        stats[split] = {"clips": len(clips), "hours": round(sum(
            (x["end_frame"] - x["start_frame"]) / x["sample_rate"] for x in clips) / 3600, 5)}
    outputs["hgx_candidates.jsonl"] = jsonl(pending)
    outputs["excluded.jsonl"] = jsonl(held)
    report = {"snapshot_sha256": fingerprint(snapshot), "splits": stats, "anchors": sum(map(len, anchors.values())),
              "collections": dict(Counter(x.get("collection", "Internet Archive") for x in accepted)),
              "label_methods": dict(Counter(x["label_method"] for x in accepted)),
              "accepted_by_join": dict(Counter(x["join"] for x in accepted)),
              "hgx_candidates": len(pending), "hgx_pending": sum(x["decision_key"] not in decisions for x in pending),
              "excluded_by_reason": dict(Counter(x["reason"] for x in held)),
              "files_sha256": {k: hashlib.sha256(v).hexdigest() for k,v in outputs.items()}}
    if nara_dir is not None:
        report["nara_verification_sha256"] = hashlib.sha256((nara_dir / "verification.json").read_bytes()).hexdigest()
    for filename, content in outputs.items():
        atomic_write(out / filename, content)
    atomic_write(out / "report.json", json.dumps(report, indent=2).encode())
    print(json.dumps({k:v for k,v in report.items() if k not in ("files_sha256", "snapshot_sha256")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nara-dir", type=Path, default=NARA_RESULTS,
                        help="NARA HGX output with a verification report")
    parser.add_argument("--ia-only", action="store_true", help="Build the Internet Archive-only export")
    args = parser.parse_args()
    nara_dir = args.nara_dir if not args.ia_only and (args.nara_dir / "verification.json").is_file() else None
    if not args.ia_only and args.nara_dir != NARA_RESULTS and nara_dir is None:
        parser.error(f"Missing NARA verification report in {args.nara_dir}")
    build(args.output, nara_dir)
