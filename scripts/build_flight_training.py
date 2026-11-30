"""Export crewed-flight training clips, with listening-review labels taking precedence over machine labels."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

from build_dataset import jsonl, matching_excerpt, split_for, tokens
from clip_alignment import AlignmentChecks
from hgx_multiword_pilot import APPLIED_SLOT_POLICY, applied_slot_conflict
from flight_corpus import in_flight
sys.path.insert(0, str(Path(__file__).resolve().parent / "review"))  # review server modules
from review_transcripts import (CATALOG, LABEL_CHOICES, NARA_RESULTS, RUN, audio_assessment, db_connect,
                                label_counts, published_inputs, read_clips, repeated_transmissions,
                                review_state, sample_rank)
from label_check import excluded_types, read_choices
from timing_repairs import load_approvals, matches_review, review_cut
from snapshot_sources import ROOT, atomic_write, rows
from sg_hgx import event_references
from training_data import check_clips, validate_historical_label, wav_root
from historical_sources import PassageUsage, mission_readings

HISTORICAL = ROOT / "dataset/historical"


def overlaps_rejected(record, rejections, replaced_clip=None):
    """Only a listener-approved recut may overlap its own rejected original."""
    return any(clip_id != replaced_clip and a < record["end_frame"] and record["start_frame"] < b
               for clip_id, a, b in rejections[record["source_sha256"]])


def human_reviews(database):
    """Answer-key reviews: (saved clip, verified text or None when the clip must not be trained on).

    Legacy notes that still need a transcript are skipped so the machine label stays in use.
    """
    if not database.is_file():
        return []
    latest = {}
    with db_connect(database) as db:
        for body, in db.execute("SELECT body FROM reviews"):
            saved = json.loads(body)
            key = (saved["id"], saved["evidence"]) if "timing_repair" in saved else saved["id"]
            previous = latest.get(key)
            if previous is None or saved["feedback"]["saved_at"] > previous["feedback"]["saved_at"]:
                latest[key] = saved
    found = []
    for saved in latest.values():
        state, text = review_state(saved, saved["feedback"])
        if state == "verified" and not audio_assessment(saved["feedback"]):
            found.append((saved, text.strip()))
        elif state != "revisit":
            found.append((saved, None))
    return found


def selection_context(database, target, capture=None, reserve_reviews=True):
    reports = published_inputs(RUN / "hgx-drift", NARA_RESULTS)
    sources, clips = {}, {}
    for entry in reports:
        media, part = read_clips([entry], capture=capture)
        sources.update(media)
        clips.update((k, c) for k, c in part.items() if c["candidate"])
    reserved = defaultdict(list)
    events, reviewed_ids = set(), set()
    held_out_frames = defaultdict(list)

    def reserve(mission, get, event):
        if event:
            events.add((mission, event))
        if get is not None:
            reserved[mission].append(get)

    if reserve_reviews and database.is_file():
        with db_connect(database) as db:
            for body, in db.execute("SELECT body FROM reviews"):
                saved = json.loads(body)
                reviewed_ids.add(saved["id"])
                held_out_frames[saved["source_sha256"]].append((saved["start_frame"], saved["end_frame"]))
                reference = saved["hgx"]
                reserve(str(saved["mission"]), reference.get("get", saved.get("clock_get")), reference.get("event_id"))

    repeats = repeated_transmissions(clips.values(), reviewed_ids)
    grouped = defaultdict(list)
    for key, clip in clips.items():
        if key not in repeats:
            grouped[clip["mission"]].append(clip)
    for candidates in grouped.values() if reserve_reviews else ():
        done = sum(c["id"] in reviewed_ids for c in candidates)
        pending = sorted((c for c in candidates if c["id"] not in reviewed_ids), key=sample_rank)
        for c in pending[:max(0, target-done)]:
            held_out_frames[c["source_sha256"]].append((c["start_frame"], c["end_frame"]))
            reserve(c["mission"], c["hgx"]["get"], c["hgx"].get("event_id"))

    base = ROOT / "dataset"
    for name in ("validation", "test"):
        for line in (base / f"{name}.jsonl").read_bytes().splitlines():
            r = json.loads(line)
            held_out_frames[r["source_sha256"]].append((r["start_frame"], r["end_frame"]))
            reserve(str(r["mission"]), r["get_seconds"], r["event_id"])
    for times in reserved.values():
        times.sort()

    def eligible(mission, get, seconds, event, split="train"):
        if not in_flight(mission, get, seconds) or split_for(get) != split or (mission, event) in events:
            return False
        # Reserve the flight-director evaluation across every Apollo 13 feed, including its boundaries.
        if mission == "13" and 55*3600+46*60+46-180 <= get <= 62*3600+6*60+54+180:
            return False
        if split != "train":  # Neighbouring calls only need keeping away from training.
            return True
        times = reserved[mission]
        i = bisect_left(times, get-45)
        return i == len(times) or times[i] > get+45

    return reports, sources, clips, grouped, reviewed_ids, held_out_frames, eligible


def build(out, database, target, *, historical=True, screen_alignment=False):
    if screen_alignment and not historical:
        raise ValueError("Alignment screening requires a historical export")
    if out.resolve() in {(ROOT / "dataset/flight").resolve(), (ROOT / "dataset").resolve(),
                          (ROOT / "dataset/candidates").resolve()}:
        raise ValueError("Choose an output directory outside the frozen dataset releases")
    if (out / "train.jsonl").exists() and (not historical or out.resolve() != HISTORICAL.resolve()):
        raise ValueError("Choose a new directory or rebuild the canonical historical export")
    # Listening reviews are training labels, so the answer key is no longer held out.
    reports, sources, clips, grouped, reviewed_ids, held_out_frames, eligible = selection_context(
        database, target, reserve_reviews=not historical)
    reviews = human_reviews(database) if historical else []
    # A follow-up listen belongs to the exact approved cut. Its original audition
    # remains the evidence for the repair and for the random-sample quality check.
    cut_reviews = {(s["id"], s["evidence"]): (s, text) for s, text in reviews if "timing_repair" in s}
    reviews = [(s, text) for s, text in reviews if "timing_repair" not in s]
    # Label types that failed the answer-key check and that the listener chose to leave out.
    left_out = excluded_types(label_counts((saved, saved["feedback"]) for saved, _ in reviews),
                              read_choices(LABEL_CHOICES)) if historical else set()
    reviewed_ids = {saved["id"] for saved, _ in reviews}
    approvals, approvals_sha = load_approvals() if historical else ({}, None)
    repairs = {s["id"]: approvals[s["id"]] for s, _ in reviews
               if s["id"] in approvals and matches_review(approvals[s["id"]], s)}
    cuts = {s["id"]: review_cut(repairs[s["id"]], s, sources[s["source_identity"]]) for s, _ in reviews
            if s["id"] in repairs and s["source_identity"] in sources}
    rejected_frames = defaultdict(list)
    for saved, text in reviews:
        if text is None or saved["id"] in repairs:
            rejected_frames[saved["source_sha256"]].append((saved["id"], saved["start_frame"], saved["end_frame"]))
        if cut := cuts.get(saved["id"]):
            followup = cut_reviews.get((cut["id"], cut["evidence"]))
            if followup and followup[1] is None:
                rejected_frames[cut["source_sha256"]].append((cut["id"], cut["start_frame"], cut["end_frame"]))

    base = ROOT / "dataset"
    accepted, seen_events, intervals = [], set(), defaultdict(list)
    usage = PassageUsage()
    withheld = Counter()
    by_interval = {(c["source_sha256"], c["start_frame"], c["end_frame"]): c for c in clips.values()}
    current_sources = set()
    reconsidered_segments = set()
    if historical:
        # Reserve the established evaluation sample even when a reel gets new decisions.
        fresh = published_inputs(RUN / "hgx-historical", RUN / "hgx-historical-nara")
        current_sources = {entry[3]["content_sha256"] for entry in fresh}
        grouped = defaultdict(list)
        for c in clips.values():
            if c["source_sha256"] not in current_sources:
                grouped[c["mission"]].append(c)
        for entry in fresh:
            media, part = read_clips([entry])
            sources.update(media)
            grouped[entry[4]].extend(c for c in part.values() if c["candidate"])
            reconsidered_segments.update(c["segment_id"] for c in part.values() if c["status"] != "unmatched")
        reports = list({entry[2]: entry for entry in [*reports, *fresh]}.values())

    timing = AlignmentChecks(reports, cross_window_only=not screen_alignment) if historical else None
    machine_holds = {}

    def bind(record, split):
        reason = None
        if record["label_method"] == "word_decisions":
            reason = applied_slot_conflict(record["matched_transcript"], record["edits"])
        if not reason and (screen_alignment or split == "train"):
            reason = timing.reason(record)
        if reason:
            withheld[reason] += 1
            machine_holds[(split, record["id"], reason)] = {
                "split": split, "reason": reason,
                **{k: record[k] for k in ("id", "mission", "reel", "segment", "asr_identity", "source_sha256",
                                          "sample_rate", "start_frame", "end_frame", "label_method", "text")}}
            return False
        m, event, get = str(record["mission"]), record["event_id"], record["get_seconds"]
        ref = mission_readings(m).support(event, get, record.get("matched_transcript", record["text"]),
                                          record.get("reference"), linked=True)
        if ref is None:
            withheld["no_corresponding_historical_passage"] += 1
            return False
        if record["label_method"] != "reference_match" and not record.get("decision"):
            clip = by_interval.get((record["source_sha256"], record["start_frame"], record["end_frame"]))
            decision = record.get("decision_key")
            if (not decision and clip and clip["status"] == record["label_method"]
                    and tokens(clip["original"]) == tokens(record["asr_text"])
                    and tokens(clip["text"]) == tokens(record["text"])):
                decision = clip["hgx"].get("decision")
            if not decision:
                withheld["no_hgx_decision"] += 1
                return False
            record["decision"] = decision
        record.update(historical_reference=ref, reference=ref["edition"], source_url=ref["source_url"])
        validate_historical_label(record)
        return True

    evaluation = {"validation": [], "test": []}

    def add(record, replaced_clip=None):
        m, event, get = str(record["mission"]), record["event_id"], record["get_seconds"]
        start, end = record["start_frame"], record["end_frame"]
        if overlaps_rejected(record, rejected_frames, replaced_clip) or any(
                a < end and start < b for a,b in held_out_frames[record["source_sha256"]]):
            return
        # The evaluation hours on every mission supply validation and test clips.
        split = split_for(get) if historical else "train"
        if split is None:
            return
        if split == "train" and record["label_method"] in left_out:
            withheld[f"label_type_left_out:{record['label_method']}"] += 1
            return
        if not eligible(m, get, (end-start)/record["sample_rate"], event, split) or (not historical and (m,event) in seen_events):
            return
        spans = intervals[record["source_sha256"]]
        i = bisect_left(spans, (start, end))
        if (i and spans[i-1][1] > start) or (i < len(spans) and spans[i][0] < end):
            return
        if historical and record["label_method"] != "human_verified":
            if not bind(record, split):
                return
            ref = record["historical_reference"]
            if (any(not eligible(m, p["get_seconds"], (end-start)/record["sample_rate"], p["event_id"], split)
                    for p in ref["parts"]) or not usage.claim(m, event, split, ref)):
                return
        spans.insert(i, (start, end))
        record["split"] = split
        (accepted if split == "train" else evaluation[split]).append(record)
        seen_events.add((m,event))

    held_splits = {}
    if historical:
        for name in ("validation", "test"):
            held_splits[name] = [
                r for r in map(json.loads, (base / f"{name}.jsonl").read_bytes().splitlines())
                if not overlaps_rejected(r, rejected_frames) and bind(r, name)
                and usage.claim(str(r["mission"]), r["event_id"], name, r["historical_reference"])
            ]

    # Human labels first, so they take precedence over machine labels for the same interval.
    for saved, text in sorted(reviews, key=lambda r: r[0]["id"]):
        repair = repairs.get(saved["id"])
        if text is None:
            withheld["human_unusable_or_audio_flagged"] += 1
            if not repair:
                continue
        if saved["source_identity"] not in sources:
            withheld["human_source_unavailable"] += 1
            continue
        s, ref, feedback = sources[saved["source_identity"]], saved["hgx"], saved["feedback"]
        get = feedback.get("get_seconds", ref.get("get", saved.get("clock_get")))
        if get is None:
            withheld["human_without_mission_time"] += 1
            continue
        m = str(saved["mission"])
        event = (feedback.get("event_id") or ref.get("event_id")
                 or (f"sg{m}-line-{ref['line']}" if "line" in ref else f"review-{saved['id']}"))
        before = len(accepted) + sum(map(len, evaluation.values()))
        record = dict(id=saved["id"], mission=int(m), event_id=event, get_seconds=get, speaker=ref.get("speaker"),
                 split="train", reel=saved["reel"], audio_file=s["path"], container=s["container"],
                 source_frames=s["frames"], source_sha256=saved["source_sha256"], source_size=s["size"],
                 sample_rate=s["sample_rate"], channels=s["source_channels"], mix=s["mix"],
                 start_frame=saved["start_frame"], end_frame=saved["end_frame"], segment=saved["segment_id"],
                 asr_identity=saved["source_identity"], collection=saved["collection"], asr_text=saved["original"],
                 text=text, label_method="human_verified", reference="listening_review",
                 machine_text=saved["text"], reviewed_at=feedback.get("saved_at"))
        if repair:
            cut = cuts[saved["id"]]
            record.update({key: cut[key] for key in ("id", "start_frame", "end_frame", "text",
                                                      "reviewed_at", "timing_repair")})
            followup = cut_reviews.get((cut["id"], cut["evidence"]))
            if followup:
                latest, text = followup
                if text is None:
                    withheld["human_rejected_timing_repair"] += 1
                    continue
                record.update(text=text, reviewed_at=latest["feedback"]["saved_at"])
        add(record, saved["id"] if repair else None)
        if len(accepted) + sum(map(len, evaluation.values())) == before:
            withheld["human_reserved_or_overlap"] += 1
    for line in (base / "train.jsonl").read_bytes().splitlines():
        record = json.loads(line)
        if record["source_sha256"] in current_sources:
            continue
        record["audio_file"] = str(wav_root() / record["audio_file"])
        add(record)
    unsupported_keeps = Counter()
    for m, candidates in sorted(grouped.items()):
        alternate_readings = {}
        if not historical and (ROOT / "inputs" / m / "scraped_data/utterance_events.tsv").is_file():
            alternate_readings = {r["event_id"]: r["readings"] for r in event_references(m)[1].values()}
        for c in sorted(candidates, key=lambda c: (c["collection"] != "NARA", c["id"])):
            if c["id"] in reviewed_ids:
                continue
            s, ref = sources[c["source_identity"]], c["hgx"]
            event = ref.get("event_id") or f"sg{m}-line-{ref['line']}"
            label = ref.get("reference_text", c["text"]).strip()
            reference = ref.get("reference", "mission_master")
            if not historical and c["status"] == "hgx_keep":
                # As in the Apollo 15 export, retaining ASR requires an edition that supports it.
                words = tokens(label)
                for name, reading in alternate_readings.get(event, {}).items():
                    excerpt = matching_excerpt(words, reading)
                    if tokens(excerpt) == words:
                        label, reference = excerpt, name
                        break
                else:
                    unsupported_keeps[m] += 1
                    continue
            add(dict(id=c["id"], mission=int(m), event_id=event, get_seconds=ref["get"], speaker=ref["speaker"],
                     split="train", reel=c["reel"], audio_file=s["path"], container=s["container"],
                     source_frames=s["frames"], source_sha256=c["source_sha256"], source_size=s["size"],
                     sample_rate=s["sample_rate"], channels=s["source_channels"], mix=s["mix"],
                     start_frame=c["start_frame"], end_frame=c["end_frame"], segment=c["segment_id"],
                     asr_identity=c["source_identity"], collection=c["collection"], asr_text=c["original"],
                     text=label, label_method=c["status"], reference=reference, decision=ref.get("decision"),
                     source_url=ref.get("source_url"),
                     **({"matched_transcript": ref["matched_transcript"]} if "matched_transcript" in ref else {})))
    candidates = base / "candidates/report.json"
    if historical and candidates.is_file():
        # The frozen multiword pilot already replayed the bounded HGX choices and
        # applied clip, split, and overlap checks. Recheck historical wording here.
        from hgx_multiword_pilot import checked
        sha = json.loads(candidates.read_bytes())["manifest_sha256"]
        for line in checked(candidates.parent / sha / "candidates.jsonl", sha).splitlines():
            r = json.loads(line)
            if r["method"] != "word_decisions" or r["segment_id"] in reconsidered_segments:
                continue
            s = sources[r["source_identity"]]
            if s["content_sha256"] != r["source_sha256"] or s["sample_rate"] != r["rate"]:
                raise ValueError(f"Multiword source changed: {r['id']}")
            if not r["edits"] or any(e["choice"] not in {"keep", "replace"} for e in r["edits"]):
                raise ValueError(f"Incomplete HGX decisions: {r['id']}")
            add(dict(id=r["id"], mission=int(r["mission"]), event_id=r["event_id"], get_seconds=r["get_seconds"],
                     split="train", reel=r["reel"], audio_file=s["path"], container=s["container"],
                     source_frames=s["frames"], source_sha256=r["source_sha256"], source_size=s["size"],
                     sample_rate=r["rate"], channels=s["source_channels"], mix=s["mix"],
                     start_frame=r["sf"], end_frame=r["ef"], segment=r["segment_id"],
                     asr_identity=r["source_identity"], asr_text=r["original"], text=r["proposed_text"],
                     label_method=r["method"], decision=r["decision"], edits=r["edits"], matched_transcript=r["reference"]))
    accepted.sort(key=lambda r: (int(r["mission"]), r["get_seconds"], r["id"]))
    data = jsonl(accepted)
    count, seconds = Counter(), Counter()
    for r in accepted:
        m = str(r["mission"])
        count[m] += 1
        seconds[m] += (r["end_frame"]-r["start_frame"])/r["sample_rate"]
    catalog_rows = rows(CATALOG)
    catalog = {r["key"] for r in catalog_rows}
    missions = sorted({r["mission"] for r in catalog_rows}, key=int)
    planned = Counter(r["mission"] for r in catalog_rows)
    planned.update(entry[4] for entry in reports if entry[2] not in catalog)
    published = Counter(entry[4] for entry in reports)
    ready = {entry[2] for entry in reports}
    report = {"published_recordings": len(reports), "remaining_recordings": len(catalog-ready),
              "recordings_by_mission": {m: {"published": published[m], "planned": planned[m]} for m in missions},
              "clips": len(accepted), "hours": sum(seconds.values())/3600,
              "clips_by_mission": {m: count[m] for m in missions},
              "hours_by_mission": {m: seconds[m]/3600 for m in missions}, "reserved_sample_target": target,
              "keeps_without_matching_edition": dict(unsupported_keeps),
              "train_sha256": hashlib.sha256(data).hexdigest()}
    if historical:
        holds = jsonl([machine_holds[k] for k in sorted(machine_holds)])
        atomic_write(out / "machine_holds.jsonl", holds)
        report.update(timing_policy="all_splits_extended" if screen_alignment else "train_cross_window_gap_v1",
                      word_slot_policy=APPLIED_SLOT_POLICY)
        report["listener_timing_repairs"] = {
            "ledger_sha256": approvals_sha, "approved": len(approvals), "current": len(repairs),
            "applied": sum("timing_repair" in r for group in (accepted, *evaluation.values()) for r in group)}
        report.update(historical_sources_required=True, alignment_screened=True, withheld_for_evidence=withheld,
                      by_edition=dict(Counter(r["reference"] for r in accepted)),
                      human_verified=sum(r["label_method"] == "human_verified" for r in accepted),
                      label_types_left_out=sorted(left_out),
                      files_sha256={"train.jsonl": report["train_sha256"],
                                    "machine_holds.jsonl": hashlib.sha256(holds).hexdigest()},
                      splits={"train": {"clips": len(accepted), "hours": report["hours"]}})
        for name, held in held_splits.items():
            held = sorted(held + evaluation[name], key=lambda r: (int(r["mission"]), r["get_seconds"], r["id"]))
            payload = jsonl(held)
            report["splits"][name] = {"clips": len(held), "hours": sum(
                (r["end_frame"]-r["start_frame"])/r["sample_rate"]/3600 for r in held),
                "clips_by_mission": dict(sorted(Counter(str(r["mission"]) for r in held).items(),
                                                key=lambda item: int(item[0])))}
            report["files_sha256"][f"{name}.jsonl"] = hashlib.sha256(payload).hexdigest()
            atomic_write(out / f"{name}.jsonl", payload)
    atomic_write(out / "train.jsonl", data)
    atomic_write(out / "report.json", json.dumps(report, indent=2).encode())
    if not report["remaining_recordings"]:
        check_clips(out, sample_audio=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the export to a new directory")
    parser.add_argument("--reconstruct-legacy", action="store_true", help="Reproduce the older machine evidence")
    parser.add_argument("--screen-alignment", action="store_true",
                        help="Withhold automatic labels with a dominant word gap or very weak displaced timing")
    parser.add_argument("--database", type=Path, default=RUN / "listening_reviews.sqlite3")
    parser.add_argument("--target", type=int, default=100)
    args = parser.parse_args()
    if args.reconstruct_legacy and not args.output:
        parser.error("--reconstruct-legacy requires a new --output directory")
    build(args.output or HISTORICAL, args.database, args.target, historical=not args.reconstruct_legacy,
          screen_alignment=args.screen_alignment)
