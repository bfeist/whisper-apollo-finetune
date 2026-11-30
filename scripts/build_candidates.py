"""Build the review corpus from frozen, replayable machine decisions. No model calls."""
from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import closing
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

from build_dataset import WORD, jsonl, tokens
from build_flight_training import selection_context
from hgx_multiword_pilot import APPLIED_SLOT_POLICY, applied_slot_conflict, checked, historical, read, slot_conflict
sys.path.insert(0, str(Path(__file__).resolve().parent / "review"))  # review server modules
from review_multiword import verified_items
from review_transcripts import RUN
from snapshot_sources import ROOT, atomic_write, rows

OUT = ROOT / "dataset/candidates"
PILOT = RUN / "hgx-multiword-v1"
PILOT_SLOT_POLICY = "withhold_shifted_words_and_joined_initials_v1"
SLOT_POLICIES = {APPLIED_SLOT_POLICY: applied_slot_conflict, PILOT_SLOT_POLICY: slot_conflict}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def build(out=OUT, *, slot_policy=APPLIED_SLOT_POLICY):
    check_slots = SLOT_POLICIES[slot_policy]
    base = ROOT / "dataset/flight"
    original_sha = read(base / "report.json")["train_sha256"]
    original = list(map(json.loads, checked(base / "train.jsonl", original_sha).splitlines()))
    verified = verified_items(PILOT)
    queued = {r["id"]: r for r in read(PILOT / "queue.json")}
    lookup = {r["id"]: r for r in verified.values()}
    reference_hashes = read(PILOT / "snapshot.json")["reference_hashes"]
    windows = {}
    def capture(seg, src, bounds):
        r = lookup.get(seg["id"])
        if r is None:
            return
        if (r["source_sha256"], r["source_identity"], r["sf"], r["ef"], r["original"]) != (
                src["content_sha256"], src["identity_id"], seg["sf"], seg["ef"], seg["text"]):
            raise ValueError("Frozen segment differs from the published recording")
        if seg["review"]["status"] == "unmatched" and bounds:
            windows[r["id"]] = bounds

    _, sources, clips, _, _, held, eligible = selection_context(RUN / "listening_reviews.sqlite3", 100, capture)
    by_media = defaultdict(list)
    for s in sources.values():
        by_media[s["content_sha256"]].append(s)
    by_interval = {(c["source_sha256"], c["start_frame"], c["end_frame"]): c for c in clips.values()}
    old_queue = {r["decision_key"]:r for r in records(ROOT / "dataset/hgx_candidates.jsonl")}
    prior_db = PILOT / "blind_reviews.sqlite3"
    with closing(sqlite3.connect(prior_db.as_uri()+"?mode=ro",uri=True)) as db:
        prior={r[0] for r in db.execute("SELECT id FROM blind_reviews UNION SELECT id FROM assisted_reviews")}
    # Reserve previously listened-to intervals even if their machine decisions abstained.
    for uid in prior:
        r=verified[uid]
        held[r["source_sha256"]].append((r["sf"],r["ef"]))
    prior_events={(r["mission"],queued[r["id"]]["reference_line"]) for uid,r in verified.items() if uid in prior}
    prior_times=defaultdict(list)
    for uid in prior:
        r=verified[uid]
        prior_times[r["mission"]].append(queued[r["id"]]["reference_get"])

    selected = []
    ledger = []
    seen = set()
    used = defaultdict(list)
    ids = set()
    def add(row):
        uid = row["id"]
        if uid in ids:
            raise ValueError("Candidate ID collision")
        ids.add(uid)
        m, event, get = row["mission"], row["event_id"], row["get_seconds"]
        bounds = row["sf"], row["ef"]
        start,end = bounds
        media = row["source_sha256"]
        dur = (end-start) / row["rate"]
        spans = used[media]
        i = bisect_left(spans,bounds)
        reason = None
        if (not eligible(m,get,dur,event) or any(a < end and start < b for a,b in held[media])
                or any(abs(get-t)<=45 for t in prior_times[m])):
            reason = "flight_split_or_review_hold"
        elif (m,event) in seen:
            reason = "duplicate_event"
        elif (i and spans[i-1][1] > start) or (i < len(spans) and spans[i][0] < end):
            reason = "overlapping_audio"
        if reason:
            ledger.append(dict(id=uid,origin=row["origin"],reason=reason))
            return
        if not 0 <= start < end <= sources[row["source_identity"]]["frames"] or not .35 <= dur <= 30:
            raise ValueError("Invalid clip interval")
        raw, proposed = tokens(row["original"]), tokens(row["proposed_text"])
        n = sum(a!=b for a,b in zip(raw,proposed))
        if len(raw)!=len(proposed) or n!=row["applied_count"]:
            raise ValueError("Invalid substitution count")
        row.update(review_status="pending", training_approved=False)
        spans.insert(i,bounds)
        seen.add((m,event))
        selected.append(row)

    for r in original:
        source = sources.get(r["asr_identity"])
        if not source:
            matches = [s for s in by_media[r["source_sha256"]] if s["sample_rate"]==r["sample_rate"]
                       and s["frames"]==r["source_frames"] and s["source_channels"]==r["channels"]
                       and (s["mix"]==r["mix"] or (r["mix"]=="mean" and (s["mix"]=="equal_weight_mean" or s["source_channels"]==1)))]
            if not matches:
                raise ValueError("Missing frozen recording identity for "+r["reel"])
            source = sorted(matches,key=lambda s:s["identity_id"])[0]
        if source["content_sha256"]!=r["source_sha256"] or source["sample_rate"]!=r["sample_rate"]:
            raise ValueError("Source binding differs")
        method = r["label_method"]
        diff = [(a.group(),b.group()) for a,b in zip(WORD.finditer(r["asr_text"]),WORD.finditer(r["text"]))
                if tokens(a.group())!=tokens(b.group())]
        details=[]
        decision = r.get("decision_key") or r.get("decision")
        c = clips.get(r["id"]) or by_interval.get((r["source_sha256"],r["start_frame"],r["end_frame"]))
        if method != "reference_match":
            q = old_queue.get(decision,{}).get("proposal",{})
            meta = c["hgx"] if c and c["status"]==method else {}
            old = q.get("old") or meta.get("old") or (diff[0][0] if diff else None)
            new = q.get("replacement") or meta.get("proposed") or (diff[0][1] if diff else None)
            details.append(dict(old=old,new=new,choice=method.removeprefix("hgx_")))
            decision = decision or meta.get("decision")
        add(dict(id=r["id"], origin="single", mission=str(r["mission"]), reel=r["reel"],
                 source_identity=source["identity_id"],source_sha256=r["source_sha256"],rate=r["sample_rate"],
                 sf=r["start_frame"],ef=r["end_frame"], segment_id=r["segment"],event_id=r["event_id"],
                 get_seconds=r["get_seconds"],original=r["asr_text"],proposed_text=r["text"],method=method,
                 reference=r["reference"],decision=decision,asr_identity=r["asr_identity"],edits=details,
                 proposed_count=len(details),applied_count=int(method=="hgx_replace")))
    events={}
    for mission,expected in reference_hashes.items():
        if historical(mission)[3]!=expected:
            raise ValueError("Historical reference snapshot changed")
        table=ROOT / "inputs" / mission / "scraped_data/utterance_events.tsv"
        journal=ROOT / "inputs" / mission / "flight_journal.tsv"
        if table.exists() or journal.exists():
            events[mission]={i:r["event_id"] for i,r in enumerate(rows(table if table.exists() else journal),2)}
    for uid,r in sorted(verified.items(), key=lambda item:item[1]["id"]):
        q=queued[r["id"]]
        m,line=r["mission"],q["reference_line"]
        reason=None
        if any(e["choice"]=="abstain" for e in r["edits"]):
            reason="word_abstention"
        elif conflict := check_slots(q["reference"], r["edits"]):
            reason=conflict
        elif r["id"] not in windows:
            reason="clip_timing_or_bounds"
        elif (m,line) in prior_events or any(abs(q["reference_get"]-t)<=45 for t in prior_times[m]):
            reason="review_hold"
        if reason:
            ledger.append(dict(id=uid,origin="multi",reason=reason,segment=r["id"],receipt=r["receipt"]))
            continue
        start,end=windows[r["id"]]
        event=events[m][line] if m in events else f"sg{m}-line-{line}"
        add(dict(id=uid,origin="multi",mission=m,reel=r["reel"],source_identity=r["source_identity"],
                 source_sha256=r["source_sha256"],rate=r["rate"],sf=start,ef=end,segment_id=r["id"],
                 event_id=event,get_seconds=q["reference_get"],original=r["original"],proposed_text=r["pilot_text"],
                 reference=q["reference"],reference_line=line,decision=r["receipt"],edits=r["edits"],
                 method="word_decisions",proposed_count=len(r["edits"]),
                 applied_count=sum(e["choice"]=="replace" for e in r["edits"])))
    selected.sort(key=lambda r:(int(r["mission"]),r["get_seconds"],r["id"]))
    data=jsonl(selected)
    sha=digest(data)
    by_mission=defaultdict(lambda:dict(clips=0,hours=0.0))
    cross=Counter()
    for r in selected:
        d=by_mission[r["mission"]]
        d["clips"]+=1
        d["hours"]+=(r["ef"]-r["sf"])/r["rate"]/3600
        cross[f'{r["proposed_count"]}/{r["applied_count"]}']+=1
    excluded=jsonl(ledger)
    report=dict(schema=1,manifest_sha256=sha,withheld_sha256=digest(excluded),input_baseline=original_sha,
                input_multiword=read(PILOT/"progress.json")["manifest_sha256"],input_counts=[len(original),len(verified)],
                clips=len(selected),hours=sum(d["hours"] for d in by_mission.values()),by_mission=by_mission,
                proposed_applied=cross,excluded=Counter(r["origin"]+"/"+r["reason"] for r in ledger),training_approved=0)
    if len(selected)+len(ledger)!=len(original)+len(verified):
        raise ValueError("Incomplete reconciliation")
    report["word_slot_policy"] = slot_policy
    folder=out/sha
    atomic_write(folder/"candidates.jsonl",data)
    atomic_write(folder/"withheld.jsonl",excluded)
    atomic_write(out/"report.json",json.dumps(report,indent=2).encode())
    print(json.dumps(report,indent=2),flush=True)


def verify(out=OUT):
    report = read(out / "report.json")
    policy = report.get("word_slot_policy")
    if policy is not None and policy not in SLOT_POLICIES:
        raise ValueError(f"Unknown word slot policy: {policy}")
    check_slots = SLOT_POLICIES.get(policy)
    folder = out / report["manifest_sha256"]
    candidates = list(map(json.loads, checked(folder / "candidates.jsonl", folder.name).splitlines()))
    withheld = list(map(json.loads, checked(folder / "withheld.jsonl", report["withheld_sha256"]).splitlines()))
    counts = Counter()
    intervals = defaultdict(list)
    events = set()
    ids = set()
    hours = 0.0
    for r in candidates:
        event = (r["mission"],r["event_id"])
        before,after = tokens(r["original"]),tokens(r["proposed_text"])
        edits = r["edits"]
        if check_slots and r["method"] == "word_decisions" and check_slots(r["reference"], edits):
            raise ValueError("Selected candidate violates the word slot policy")
        applied = sum(a!=b for a,b in zip(before,after))
        if (r["id"] in ids or event in events or len(before)!=len(after) or applied!=r["applied_count"]
                or applied!=sum(e["choice"]=="replace" for e in edits) or len(edits)!=r["proposed_count"]
                or any(e["choice"] not in ("replace","keep") for e in edits)
                or r["training_approved"] is not False or r["review_status"]!="pending"):
            raise ValueError("Candidate wording, identity, or status differs")
        ids.add(r["id"])
        events.add(event)
        intervals[r["source_sha256"]].append((r["sf"],r["ef"]))
        counts[f'{len(edits)}/{applied}'] += 1
        hours += (r["ef"]-r["sf"])/r["rate"]/3600
    for spans in intervals.values():
        spans.sort()
        if any(a[1]>b[0] for a,b in zip(spans,spans[1:])):
            raise ValueError("Candidate intervals overlap")
    for r in withheld:
        if r["id"] in ids:
            raise ValueError("Repeated or selected withheld ID")
        ids.add(r["id"])
    if (len(candidates)!=report["clips"] or len(ids)!=sum(report["input_counts"]) or
            counts!=report["proposed_applied"] or abs(hours-report["hours"])>1e-8 or report["training_approved"]!=0):
        raise ValueError("Candidate report differs")
    print(f"Verified {len(candidates):,} pending candidates and {len(withheld):,} withheld records.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check the existing candidate manifest and exclusion ledger")
    parser.add_argument("--withhold-slot-conflicts", action="store_true",
                        help="Build or verify the broader original dataset/candidates-slot-check pilot")
    args=parser.parse_args()
    output = OUT.with_name("candidates-slot-check") if args.withhold_slot_conflicts else OUT
    if not args.verify:
        build(output, slot_policy=PILOT_SLOT_POLICY if args.withhold_slot_conflicts else APPLIED_SLOT_POLICY)
    verify(output)

