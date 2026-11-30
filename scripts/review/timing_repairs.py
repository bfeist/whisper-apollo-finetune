"""Publish listener-selected frame repairs and bind them to the exact review used in a build."""
import argparse
from contextlib import closing
from hashlib import sha256
import io
import json
from pathlib import Path
import sqlite3
from tempfile import gettempdir
import wave

from review_transcripts import fingerprint, review_state
from snapshot_sources import atomic_write

LEDGER = Path(__file__).with_name("approved_timing_repairs.json")


def target_for(clip):
    state, text = review_state(clip, clip["feedback"])
    if state == "verified":
        return "human_verified", text.strip()
    if state == "unusable":
        # The listener later endorsed the displayed wording on a different interval.
        return "machine_intended", clip["text"].strip()
    raise ValueError(f"Review has no timing-repair target: {clip['id']}")


def comparison_key(repair, sides):
    evidence = [repair["clip_id"], repair["source_sha256"], repair["target_text"], repair["sample_rate"]]
    for side in sides:
        evidence.append([side, *repair[side + "_frames"]])
    return sha256(json.dumps(evidence).encode()).hexdigest()


def validate_receipt(r):
    original, proposed = r["original_frames"], r["proposed_frames"]
    rate = r["sample_rate"]
    if not (type(rate) is int and rate > 0 and all(
            len(pair) == 2 and all(type(n) is int for n in pair) and 0 <= pair[0] < pair[1]
            for pair in (original, proposed))):
        raise ValueError("Invalid timing-repair interval")
    if (original == proposed or not .35 * rate <= proposed[1] - proposed[0] <= 30 * rate
            or r["verdict"] != "proposed" or r["verdict_revision"] < 1 or not r["target_text"].strip()
            or r["target_source"] not in {"human_verified", "machine_intended"}
            or r["clip_id"] != fingerprint([r["source_identity"], r["segment"], *original])
            or sorted(r["display_order"]) != ["original", "proposed"]
            or comparison_key(r, r["display_order"]) != r["review_key"]):
        raise ValueError(f"Invalid listener decision for {r['clip_id']}")


def checked_wav(pilot, cut, rate):
    path = (pilot / cut["wav"]).resolve()
    if not path.is_relative_to(pilot):
        raise ValueError("Audio outside timing-repair pilot")
    data = path.read_bytes()
    if sha256(data).hexdigest() != cut["wav_sha256"]:
        raise ValueError(f"Pilot audio changed: {path}")
    with wave.open(io.BytesIO(data)) as wav:
        if (wav.getnframes() != cut["end_frame"] - cut["start_frame"]
                or (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (rate, 1, 2)):
            raise ValueError(f"Audio and frame evidence disagree: {path}")
    return cut["wav_sha256"]


def publish(pilot, output):
    """Reconcile the entire selected pilot, so a later vote can withdraw an approval."""
    # Serialize the read/merge/replace across local publishers; an interrupted process releases its lock.
    key = sha256(str(output.resolve()).casefold().encode()).hexdigest()
    with closing(sqlite3.connect(Path(gettempdir()) / f"apollo-timing-publish-{key}.sqlite3")) as lock:
        lock.execute("BEGIN IMMEDIATE")
        return publish_locked(pilot, output)


def publish_locked(pilot, output):
    pilot = pilot.resolve()
    manifest_data = (pilot / "manifest.json").read_bytes()
    manifest = json.loads(manifest_data)
    snapshot = (pilot / "snapshot.json").read_bytes()
    if sha256(snapshot).hexdigest() != manifest["snapshot_sha256"]:
        raise ValueError("Timing-repair review snapshot changed")
    saved = {r["id"]: r for r in json.loads(snapshot)}
    with closing(sqlite3.connect((pilot / "verdicts.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        votes = {key: (rev, stamp) for key, rev, stamp in db.execute(
            "SELECT key, revision, saved_at FROM verdicts WHERE verdict = 'proposed'")}
    approved = []
    for row in manifest["rows"]:
        if row["status"] != "changed":
            continue
        clip = saved[row["id"]]
        original, proposed = row["original"], row["proposed"]
        repair = dict(clip_id=clip["id"], segment=clip["segment_id"], source_identity=clip["source_identity"],
                      source_sha256=clip["source_sha256"], sample_rate=clip["sample_rate"],
                      original_frames=[original["start_frame"], original["end_frame"]],
                      proposed_frames=[proposed["start_frame"], proposed["end_frame"]],
                      target_source=row["target_source"], target_text=row["target_text"])
        # The saved comparison key commits to the shuffled order in which the two cuts were heard.
        orders = [["original", "proposed"], ["proposed", "original"]]
        matched = [(comparison_key(repair, order), order) for order in orders
                   if comparison_key(repair, order) in votes]
        if not matched:
            continue
        if len(matched) != 1:
            raise ValueError(f"Conflicting verdicts for {clip['id']}")
        key, order = matched[0]
        rev, stamp = votes.pop(key)
        if (row["segment"] != clip["segment_id"] or row["source_sha256"] != clip["source_sha256"]
                or row["source_identity"] != clip["source_identity"] or row["sample_rate"] != clip["sample_rate"]
                or row["saved_evidence"] != clip["evidence"] or row["feedback"] != clip["feedback"]
                or repair["original_frames"] != [clip["start_frame"], clip["end_frame"]]
                or target_for(clip) != (row["target_source"], row["target_text"])):
            raise ValueError(f"Pilot and saved review disagree: {clip['id']}")
        repair.update(review_evidence=clip["evidence"], review_revision=clip["feedback"]["revision"],
                      saved_review_sha256=fingerprint(clip), review_key=key, display_order=order,
                      verdict="proposed", verdict_revision=rev, verdict_saved_at=stamp,
                      original_wav_sha256=checked_wav(pilot, original, clip["sample_rate"]),
                      proposed_wav_sha256=checked_wav(pilot, proposed, clip["sample_rate"]))
        validate_receipt(repair)
        approved.append(repair)
    if votes or len({r["clip_id"] for r in approved}) != len(approved):
        raise ValueError("Could not reconcile all approved verdicts with unique comparisons")
    manifest_sha = sha256(manifest_data).hexdigest()
    pilots = read_pilots(output.read_bytes()) if output.exists() else {}
    pilots[manifest_sha] = dict(snapshot_sha256=manifest["snapshot_sha256"],
                                repairs=sorted(approved, key=lambda r: r["clip_id"]))
    collect_approvals(pilots)
    ledger = dict(schema=2, pilots=dict(sorted(pilots.items())))
    atomic_write(output, (json.dumps(ledger, ensure_ascii=False, indent=2) + "\n").encode("utf8"))
    return len(approved)


def read_pilots(data):
    ledger = json.loads(data)
    if ledger["schema"] == 1:
        return {ledger["pilot_manifest_sha256"]: dict(snapshot_sha256=ledger["snapshot_sha256"],
                                                     repairs=ledger["repairs"])}
    if ledger["schema"] == 2:
        return ledger["pilots"]
    raise ValueError("Unknown timing repair schema")


def collect_approvals(pilots):
    approvals = {}
    for pilot in pilots.values():
        for r in pilot["repairs"]:
            validate_receipt(r)
            if r["clip_id"] in approvals:
                raise ValueError(f"Duplicate timing repair: {r['clip_id']}")
            approvals[r["clip_id"]] = r
    return approvals


def load_approvals(path=LEDGER):
    data = path.read_bytes()
    return collect_approvals(read_pilots(data)), sha256(data).hexdigest()


def matches_review(repair, saved):
    return (repair["saved_review_sha256"] == fingerprint(saved)
            and repair["review_evidence"] == saved["evidence"]
            and repair["review_revision"] == saved["feedback"]["revision"]
            and repair["original_frames"] == [saved["start_frame"], saved["end_frame"]]
            and (repair["target_source"], repair["target_text"]) == target_for(saved))


def repaired_fields(repair, saved, source):
    if (source["content_sha256"] != saved["source_sha256"] or source["content_sha256"] != repair["source_sha256"]
            or source["identity_id"] != repair["source_identity"] or source["sample_rate"] != repair["sample_rate"]
            or source["key"] != repair["segment"].rsplit("/", 2)[0]
            or max(repair["original_frames"][1], repair["proposed_frames"][1]) > source["frames"]):
        raise ValueError(f"Timing repair source changed: {saved['id']}")
    start, end = repair["proposed_frames"]
    return dict(id=fingerprint([source["identity_id"], saved["segment_id"], start, end]),
                start_frame=start, end_frame=end, text=repair["target_text"], reviewed_at=repair["verdict_saved_at"],
                timing_repair=dict(original_clip_id=saved["id"], original_frames=repair["original_frames"],
                                   review_key=repair["review_key"], receipt_sha256=fingerprint(repair),
                                   verdict_revision=repair["verdict_revision"], target_source=repair["target_source"],
                                   proposed_wav_sha256=repair["proposed_wav_sha256"]))


def review_cut(repair, original, source):
    """Identify a fresh review by the approved audio and wording, independently of the old vote."""
    fields = repaired_fields(repair, original, source)
    cut = {**original, **fields}
    cut.pop("feedback", None)
    cut.pop("evidence")
    cut["evidence"] = fingerprint(cut)
    return cut


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path, help="Pilot containing the frozen manifest, snapshot, audio and verdicts")
    parser.add_argument("--output", type=Path, default=LEDGER)
    args = parser.parse_args()
    print(f"Published {publish(args.pilot, args.output)} timing repairs to {args.output}")
