"""Match completed Whisper reels to mission transcripts and apply bounded HGX word edits."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import lru_cache
import gzip
import hashlib
import html
import json
from pathlib import Path
import re
import time

from build_dataset import WORD, assess, clean_reference, fingerprint, jsonl, references as event_readings, tokens
from hgx_edits import SYSTEM, judge_batch, settings
from historical_sources import covered_missions, mission_readings
from snapshot_sources import ROOT, atomic_write, rows
import sg_keep_review
from tape_clock import clock_get, fit_clock

STORE = ROOT / "runs/sg"
BASELINE = STORE / "hgx"
OUT = STORE / "hgx-drift"
HISTORICAL_OUT = STORE / "hgx-historical"
VERSION = "sg-hgx-drift-v1"


def timestamp(value):
    m = re.fullmatch(r"(-?)(\d{1,3}):(\d{2}):(\d{2})", value.strip())
    if m and int(m[3]) < 60 and int(m[4]) < 60:
        return (-1 if m[1] else 1) * (3600 * int(m[2]) + 60 * int(m[3]) + int(m[4]))


def index_grams(events):
    """Six-word phrases that are unique in the mission and start near the beginning of a row."""
    grams = {}
    for get, line, _, _, words, _ in events:
        for j in range(len(words) - 5):
            gram = tuple(words[j:j+6])
            value = (get, line) if j <= 3 else None
            if gram in grams and grams[gram] != value:
                value = None
            grams[gram] = value
    return grams


def event_references(mission):
    """Technical air-to-ground events from a mission's reconciled event table and journals.

    Each event uses the best available reading: a recorded human choice, then the ALSJ, AFJ and
    printed transcript. The details keep every reading and the stable event ID for HGX and review.
    """
    base = ROOT / "inputs" / mission
    files = [base / f"scraped_data/{name}.tsv" for name in ("utterance_events", "journal_alsj", "journal_afj")]
    wording = base / "review/wording.tsv"
    human = {row["event_id"]: row for row in rows(wording) if row["status"] == "human"} if wording.is_file() else {}
    groups = {event for row in human.values() for event in row["group_events"].split(";") if event}
    journals = {name: {row["block_key"]: row["text"] for row in rows(path)}
                for name, path in zip(("alsj", "afj"), files[1:]) if path.is_file()}
    events, details = [], {}
    for line, row in enumerate(rows(files[0]), 2):
        if (row["type"] != "T" or not row["get_seconds"] or row["get_basis"] == "inherited"
                or row["event_id"] in groups):
            continue
        readings = event_readings(row, journals, human)
        preferred = next((name for name in ("human", "alsj", "afj", "printed") if name in readings), None)
        if preferred is None:
            continue
        text = readings[preferred]
        events.append((int(row["get_seconds"]), line, row["who"], text, tokens(text), list(WORD.finditer(text))))
        details[line] = {"event_id": row["event_id"], "reference": preferred, "readings": readings}
    events.sort(key=lambda e: (e[0], e[1]))
    present = [path for path in (*files, wording) if path.is_file()]
    digest = fingerprint([hashlib.sha256(path.read_bytes()).hexdigest() for path in present])
    return (events, [e[0] for e in events], index_grams(events), digest), details


@lru_cache(maxsize=None)
def load_references(mission):
    """Reference data and per-line details for a mission.

    Missions with a reconciled event table use it. The others fall back to their legacy master
    utterance file, which has a single reading per line and no details.
    """
    if (ROOT / "inputs" / mission / "scraped_data/utterance_events.tsv").is_file():
        return event_references(mission)
    journal = ROOT / "inputs" / mission / "flight_journal.tsv"
    if journal.is_file():
        events, details, seen = [], {}, set()
        for line, row in enumerate(rows(journal), 2):
            get, text = int(row["get_seconds"]), row["text"]
            identity = (get, row["speaker"].casefold(), tuple(tokens(text)))
            if identity in seen:
                continue
            seen.add(identity)
            events.append((get, line, row["speaker"], text, tokens(text), list(WORD.finditer(text))))
            details[line] = {"event_id": row["event_id"], "reference": row["edition"],
                             "readings": {row["edition"]: text}, "source_url": row["url"]}
        events.sort(key=lambda e: (e[0], e[1]))
        digest = hashlib.sha256(journal.read_bytes()).hexdigest()
        return (events, [e[0] for e in events], index_grams(events), digest), details
    return references(mission), None


@lru_cache(maxsize=None)
def references(mission):
    path, = (ROOT / "inputs" / mission).glob("*utterances.csv")
    data = path.read_bytes()
    events = []
    for line_no, line in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        fields = line.split("|")
        if len(fields) < 4:
            continue
        clock, kind, speaker, text = fields[:4]
        if mission == "17":
            clock = fields[1]
            if not speaker.strip() or speaker.strip().upper() in {"PAO", "REPORTER"}:
                continue
        elif kind.strip() not in ({"T", "C"} if mission == "13" else {"T"}):
            continue
        get = timestamp(clock)
        text = clean_reference(html.unescape(text.strip()))
        if get is None or not text or not speaker.strip():
            continue
        words = tokens(text)
        events.append((get, line_no, speaker, text, words, list(WORD.finditer(text))))
    events.sort(key=lambda x: (x[0], x[1]))
    return events, [e[0] for e in events], index_grams(events), hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=None)
def historical_references(mission):
    """Use source-linked dialogue for production. Legacy references support frozen replays."""
    path = ROOT / "inputs" / mission / "historical_readings.tsv"
    events, details = [], {}
    seen = {}
    for line, row in enumerate(rows(path), 2):
        get, text = int(row["get_seconds"]), row["text"]
        words = tokens(text)
        key = get, tuple(words), row["speaker"].casefold() if len(words) < 6 else ""
        # Several editions can report the same call with a role or a surname.
        # Keep competing turns within a single edition for the ambiguity check.
        documents = seen.setdefault(key, set())
        if documents and row["chapter_sha256"] not in documents:
            documents.add(row["chapter_sha256"])
            continue
        documents.add(row["chapter_sha256"])
        events.append((get, line, row["speaker"], text, words, list(WORD.finditer(text))))
        details[line] = dict(event_id=row["event_id"], reference=row["edition"],
                             readings={row["edition"]: text}, source_url=row["url"])
    events.sort(key=lambda e: e[:2])
    return (events, [e[0] for e in events], index_grams(events), hashlib.sha256(path.read_bytes()).hexdigest()), details


def finished_source(folder):
    metadata = json.loads((folder / "source.json").read_bytes())
    frames = metadata["identity"]["frames"]
    chunks = sorted((folder / "chunks").glob("c*/chunk.json"))
    if not chunks:
        return None
    last = json.loads(chunks[-1].read_bytes())
    if last["nominal_frames"][1] != frames:
        return None
    end = 0
    receipts = []
    for i, p in enumerate(chunks):
        c = json.loads(p.read_bytes())
        if (c["index"] != i or c["nominal_frames"][0] != end or c["cut_frames"][0] != (receipts[-1][1]["cut_frames"][1] if receipts else 0)
                or c["identity_id"] != folder.name or c["status"] != "complete" or not c.get("alignment")):
            return None
        receipts.append((p, c))
        end = c["nominal_frames"][1]
    if receipts[-1][1]["cut_frames"][1] != frames:
        return None
    return metadata["source"], receipts


def anchor_points(segments, rate, grams):
    points = []
    for seg in segments:
        if "aligned" not in seg["flags"]:
            continue
        words = tokens(seg["text"])
        hits = {grams.get(tuple(words[i:i+6])) for i in range(min(4, len(words)-5))}
        hits.discard(None)
        if len(hits) == 1:
            get, event = hits.pop()
            points.append((seg["sf"] / rate, get, event))
    return sorted(points)


def predict(t, anchors, times):
    near = anchors[bisect_left(times, t-180):bisect_right(times, t+180)]
    if len(near) < 2:
        return None
    near = sorted(near, key=lambda a: abs(a[0]-t))
    best = near[0]
    offset = best[1] - best[0]
    if abs(best[0]-t) > 75:
        return None
    for local, get, event in near[1:]:
        if event != best[2] and abs(local-best[0]) >= 3:
            if abs(get-local-offset) > 9:
                return None
            return t + (offset + get-local)/2
    return None


def matched_reading(asr, events):
    """Find one contiguous reference span that accounts for the full segment."""
    words = tokens(asr)
    n = len(words)
    if n < 3:
        return None
    matches = []
    for get, line, speaker, text, ref, offsets in events:
        for j in range(len(ref) - n + 1):
            if n < 6 and len(ref) != n:
                continue
            section = ref[j:j+n]
            if section == words:
                cost = 0
            elif n >= 5 and (section[:2] == words[:2] or section[-2:] == words[-2:]) and sum(
                a != b for a, b in zip(words, section)) == 1:
                cost = 1
            else:
                continue
            surface = text[offsets[j].start():offsets[j+n-1].end()]
            matches.append((cost, get, line, speaker, surface, text))
    if not matches:
        return None
    matches.sort()
    if len(matches) > 1 and matches[0][0] == matches[1][0]:
        return None
    return matches[0]


def word_slot(seg, index):
    # Tokenization can split one aligned word. Only change a whole aligned word.
    pos = 0
    if tokens(" ".join(w["w"] for w in seg["words"])) != tokens(seg["text"]):
        return None
    for i, w in enumerate(seg["words"]):
        length = len(tokens(w["w"]))
        if pos == index and length == 1 and not w["flags"] and w["sf"] < w["ef"]:
            return i
        pos += length
    return None


def process(key, folder, source, receipts, *, out=HISTORICAL_OUT, system=SYSTEM, reference_data=None,
            reference_details=None, source_clock=None, recheck_keeps=False):
    collection, reel = key.split("/")
    mission = "15" if collection == "sg_nara" else collection[2:]
    if reference_data is None:
        loader = historical_references if out == HISTORICAL_OUT else load_references
        reference_data, reference_details = loader(mission)
    events, event_times, grams, ref_sha = reference_data
    archive = mission_readings(mission) if out in (HISTORICAL_OUT, STORE / "hgx-historical-nara") else None
    output = out / mission / reel / folder.name
    model = settings()[2]
    signature_inputs = [VERSION, key, folder.name, ref_sha, model,
                        [(c["settings_id"], c["segments_sha256"]) for _, c in receipts]]
    if archive:
        signature_inputs.append("historical-context-v2")
    if out != OUT:
        signature_inputs.append(system)
    if reference_details is not None:
        signature_inputs.append(["nara-v1", source_clock])
    if recheck_keeps:
        if out == OUT or system != SYSTEM:
            raise ValueError("Keep review requires a separate pilot with the published first pass.")
        published = OUT / mission / reel / folder.name
        prior = json.loads((published / "report.json").read_bytes())
        signature_inputs.append([sg_keep_review.POLICY, prior["signature"], prior["sha256"]])
    signature = fingerprint(signature_inputs)
    report_file = output / "report.json"
    transcript = output / "segments.jsonl.gz"
    curve_file = output / "clock.json"
    if report_file.is_file() and transcript.is_file() and curve_file.is_file():
        report = json.loads(report_file.read_bytes())
        if (report["signature"] == signature and hashlib.sha256(transcript.read_bytes()).hexdigest() == report["sha256"]
                and hashlib.sha256(curve_file.read_bytes()).hexdigest() == report.get("clock_sha256")):
            return report
    segments = []
    for p, c in receipts:
        data = p.with_name("segments.jsonl.gz").read_bytes()
        if hashlib.sha256(data).hexdigest() != c["segments_sha256"]:
            raise ValueError(f"Whisper checksum mismatch: {p}")
        for k, line in enumerate(gzip.decompress(data).splitlines()):
            seg = json.loads(line)
            seg["id"] = f"{key}/{c['index']}/{k}"
            segments.append(seg)
    segments.sort(key=lambda s: (s["sf"], s["ef"], s["id"]))
    rate = source["sample_rate"]
    anchors = anchor_points(segments, rate, grams)
    times = [a[0] for a in anchors]
    clock = fit_clock(anchors, predict) if source_clock is None else dict(source_clock)
    clock.update(source=key, identity=folder.name, source_sha256=source["content_sha256"],
                 reference_sha256=ref_sha, signature=signature)
    pending = []
    for i, seg in enumerate(segments):
        seg["review"] = {"status": "unmatched"}
        if set(seg["flags"]) != {"aligned"} or any(w["flags"] for w in seg["words"]):
            seg["review"]["status"] = "timing_flag"
            continue
        t = seg["sf"] / rate
        get = predict(t, anchors, times) if source_clock is None else None
        via_curve = get is None
        if via_curve:
            get = clock_get(t, clock["pieces"])
        if get is None:
            seg["review"]["status"] = "unconfirmed_clock"
            continue
        if via_curve:
            seg["clock_get"] = get
        if archive:
            words = tokens(seg["text"])
            if len(words) < 3:
                continue
            passage = archive.locate(words, get-25, get+15, substitutions=True)
            if not passage:
                continue
            key_id = passage["event_id"]
            get, line = passage["get_seconds"], archive.lines[key_id]
            speaker, surface = archive.by_id[key_id]["speaker"], passage["text"]
            context = archive.context(passage)
            full = " ".join(context["matched_rows"])
        else:
            match = matched_reading(seg["text"], events[bisect_left(event_times,get-25):bisect_right(event_times,get+15)])
            if match is None:
                continue
            _, get, line, speaker, surface, full = match
        state, proposal = assess(seg["text"], {"printed": surface})
        seg["review"] = {"status": state, "line": line, "get": get, "speaker": speaker}
        readings = {"mission_master": full}
        if reference_details is not None:
            if archive:
                detail = dict(event_id=key_id, reference=passage["edition"], source_url=passage["source_url"],
                              readings={passage["edition"]: full})
                seg["review"]["matched_transcript"] = surface
            else:
                detail = reference_details[line]
            seg["review"].update(event_id=detail["event_id"], reference=detail["reference"])
            if "source_url" in detail:
                seg["review"]["source_url"] = detail["source_url"]
            readings = detail["readings"]
            if state == "reference_match":
                seg["review"]["reference_text"] = proposal["text"]
        if state != "hgx_candidate":
            continue
        slot = word_slot(seg, proposal["word_index"])
        if slot is None:
            seg["review"]["status"] = "ambiguous_word_slot"
            continue
        if reference_details is not None:
            proposal["reference"] = detail["reference"]
        item = {"id": seg["id"], "asr_text": seg["text"], "readings": readings,
                "proposal": proposal, "speaker": speaker, "previous_asr": segments[i-1]["text"] if i else "",
                "following_asr": segments[i+1]["text"] if i+1 < len(segments) else ""}
        if archive:
            item["historical_context"] = context
        decision_key = fingerprint([signature, item])
        pending.append((seg, slot, item, decision_key))
    cache = output / "decisions"
    needed = [x for x in pending if not (cache / (x[3]+".json")).is_file()]
    # Reuse a baseline answer only when its model, complete prompt inputs, raw
    # source and unmodified system prompt agree. New candidates still go to HGX.
    if recheck_keeps:
        if len(pending) != prior["hgx_candidates"] or model != prior["model"]:
            raise ValueError(f"Published HGX candidates or model changed for {key}")
        def save_recheck(entry):
            _, _, item, digest = entry
            old_key = fingerprint([prior["signature"], item])
            old = json.loads((published / "decisions" / (old_key + ".json")).read_bytes())
            if (old["id"] != item["id"] or old["model"] != model or old["key"] != old_key
                    or old["choice"] not in {"keep", "abstain", "replace"}):
                raise ValueError(f"Invalid published decision for {item['id']}")
            result = {"choice": old["choice"]}
            if old["choice"] == "keep":
                result = sg_keep_review.recheck(item, model)
            result.update(key=digest, id=item["id"], model=model, prior_key=old_key, prior_choice=old["choice"])
            atomic_write(cache / (digest + ".json"), json.dumps(result).encode())
        with ThreadPoolExecutor(max_workers=3) as pool:
            for _ in pool.map(save_recheck, needed):
                pass
        needed = []
    elif system == SYSTEM and reference_details is None:
        old_signature = fingerprint(["sg-hgx-v1", *signature_inputs[1:6]])
        old_cache = BASELINE / mission / reel / folder.name / "decisions"
        for _, _, item, digest in needed:
            old_key = fingerprint([old_signature, item])
            old_path = old_cache / (old_key + ".json")
            if old_path.is_file():
                d = json.loads(old_path.read_bytes())
                if d["key"] == old_key and d["id"] == item["id"] and d["model"] == model:
                    d.update(key=digest, baseline_key=old_key)
                    atomic_write(cache / (digest+".json"), json.dumps(d).encode())
        needed = [x for x in needed if not (cache / (x[3]+".json")).is_file()]
    for j in range(0, len(needed), 12):
        batch = needed[j:j+12]
        results, backend_model = judge_batch([x[2] for x in batch], system=system)
        for _, _, item, digest in batch:
            atomic_write(cache / (digest+".json"), json.dumps({"key": digest, "id": item["id"],
                         "model": backend_model, "choice": results[item["id"]]}).encode())
    for seg, slot, item, digest in pending:
        d = json.loads((cache / (digest+".json")).read_bytes())
        if d["id"] != seg["id"] or d["model"] != model or d["key"] != digest or d["choice"] not in {"replace","keep","abstain"}:
            raise ValueError("Invalid cached decision")
        seg["review"].update(status="hgx_"+d["choice"], decision=digest, slot=slot,
                             old=item["proposal"]["old"], proposed=item["proposal"]["replacement"])
        if d["choice"] == "replace":
            word = seg["words"][slot]
            word["w"] = WORD.sub(lambda _: item["proposal"]["replacement"], word["w"], count=1)
            seg["text"] = item["proposal"]["edited"]
    data = gzip.compress(jsonl(segments), compresslevel=3, mtime=0)
    report = {"source": key, "identity": folder.name, "source_sha256": source["content_sha256"],
              "signature": signature, "model": model, "reference_sha256": ref_sha, "chunks": len(receipts),
              "segments": len(segments), "anchors": len(anchors), "hgx_candidates": len(pending),
              "counts": dict(Counter(s["review"]["status"] for s in segments)), "sha256": hashlib.sha256(data).hexdigest()}
    curve_data = json.dumps(clock, indent=2).encode()
    report["clock_sha256"] = hashlib.sha256(curve_data).hexdigest()
    atomic_write(curve_file, curve_data)
    atomic_write(transcript, data)
    atomic_write(report_file, json.dumps(report, indent=2).encode())
    return report


def historical_catalog():
    inventory = rows(ROOT / "inputs/sg_runs/sources.tsv")
    missions = covered_missions({r["mission"] for r in inventory})
    return {r["key"] for r in inventory if r["mission"] in missions}


def monitor(workers):
    catalog = historical_catalog()
    done, active, attempts, retry_at = {}, {}, Counter(), {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while len(done) < len(catalog):
            folders = sorted((STORE / "timings").glob("*/sources/*/*/*/source.json"),
                             key=lambda p: p.stat().st_mtime, reverse=True)
            for file in folders:
                if len(active) >= workers:
                    break
                folder = file.parent
                key = "/".join(folder.parts[-3:-1])
                if key not in catalog or key in done or key in active.values() or time.time() < retry_at.get(key,0):
                    continue
                ready = finished_source(folder)
                if ready:
                    active[pool.submit(process,key,folder,*ready,out=HISTORICAL_OUT)] = key
            if not active:
                if not (STORE / "evidence/sg-queue.lock").exists() and not any(
                        t > time.time() for k,t in retry_at.items() if k not in done):
                    raise RuntimeError(f"Whisper queue ended with missing receipts: {sorted(catalog-done.keys())}")
                time.sleep(15)
                continue
            for f in wait(active, timeout=20, return_when=FIRST_COMPLETED).done:
                key = active.pop(f)
                try:
                    done[key] = f.result()
                except Exception as exc:
                    attempts[key] += 1
                    print(f"Retry {attempts[key]} {key}: {exc!r}", flush=True)
                    if attempts[key] >= 4:
                        raise
                    retry_at[key] = time.time()+min(60,5*2**attempts[key])
                    continue
                print(f"{len(done)}/{len(catalog)} {key}: {done[key]['hgx_candidates']} HGX decisions",flush=True)
                total = Counter()
                for r in done.values():
                    total.update(r["counts"])
                summary = {"complete": len(done),"expected": len(catalog), "counts": dict(total),
                           "sources": {k:v["counts"] for k,v in sorted(done.items())}}
                atomic_write(HISTORICAL_OUT / "summary.json",json.dumps(summary,indent=2).encode())
    print("All selected sources processed.",flush=True)


def verify_source(folder, report_path):
    """Replay the recorded edits and compare every published field to the Whisper output."""
    report = json.loads(report_path.read_bytes())
    source, receipts = finished_source(folder)
    key = report["source"]
    curve = None
    if "clock_sha256" in report:
        raw_clock = report_path.with_name("clock.json").read_bytes()
        if hashlib.sha256(raw_clock).hexdigest() != report["clock_sha256"]:
            raise ValueError(f"Clock checksum mismatch for {key}")
        curve = json.loads(raw_clock)
    data = report_path.with_name("segments.jsonl.gz").read_bytes()
    if (hashlib.sha256(data).hexdigest() != report["sha256"]
            or source["key"] != key or source["content_sha256"] != report["source_sha256"]):
        raise ValueError(f"Source or transcript checksum mismatch for {key}")
    output = [json.loads(line) for line in gzip.decompress(data).splitlines()]
    by_id = {seg["id"]: seg for seg in output}
    if len(output) != len(by_id):
        raise ValueError(f"Duplicate segment IDs for {key}")
    counts = Counter()
    words = failures = matched_frames = corrected_frames = 0
    for p, c in receipts:
        raw = p.with_name("segments.jsonl.gz").read_bytes()
        if hashlib.sha256(raw).hexdigest() != c["segments_sha256"]:
            raise ValueError(f"Whisper data checksum mismatch at {p}")
        failures += c["alignment"].get("failed_contexts", 0)
        for i, line in enumerate(gzip.decompress(raw).splitlines()):
            original = json.loads(line)
            segment_id = f"{key}/{c['index']}/{i}"
            result = by_id.pop(segment_id)
            if "clock_get" in result:
                t = original["sf"] / source["sample_rate"]
                if result.pop("clock_get") != clock_get(t, curve["pieces"]):
                    raise ValueError(f"Clock replay mismatch for {segment_id}")
            review = result.pop("review")
            result.pop("id")
            status = review["status"]
            counts[status] += 1
            words += len(original["words"])
            if status == "reference_match":
                matched_frames += original["ef"] - original["sf"]
            elif status == "hgx_replace":
                corrected_frames += original["ef"] - original["sf"]
            if status.startswith("hgx_"):
                digest = review["decision"]
                decision = json.loads((report_path.parent / "decisions" / (digest + ".json")).read_bytes())
                if (decision["key"] != digest or decision["id"] != segment_id
                        or decision["model"] != report["model"] or status != "hgx_" + decision["choice"]
                        or decision["choice"] not in {"replace", "keep", "abstain"}):
                    raise ValueError(f"Invalid HGX decision for {segment_id}")
            if status == "hgx_replace":
                slot = review["slot"]
                word = original["words"][slot]
                matches = list(WORD.finditer(word["w"]))
                if len(matches) != 1 or tokens(matches[0].group()) != tokens(review["old"]):
                    raise ValueError(f"Original aligned word mismatch for {segment_id}")
                word_index = sum(len(tokens(w["w"])) for w in original["words"][:slot])
                match = list(WORD.finditer(original["text"]))[word_index]
                if match.group() != review["old"]:
                    raise ValueError(f"Original text mismatch for {segment_id}")
                replacement = review["proposed"]
                word["w"] = word["w"][:matches[0].start()] + replacement + word["w"][matches[0].end():]
                original["text"] = original["text"][:match.start()] + replacement + original["text"][match.end():]
            if original != result:
                raise ValueError(f"Unexpected transcript or timing difference for {segment_id}")
    if by_id or counts != report["counts"] or len(output) != report["segments"] or len(receipts) != report["chunks"]:
        raise ValueError(f"Inconsistent output counts for {key}")
    rate = source["sample_rate"]
    return counts, {"recordings": 1, "chunks": len(receipts), "segments": len(output), "words": words,
                    "recording_seconds": source["frames"] / rate, "failed_ctc_contexts": failures,
                    "reference_match_segment_seconds": matched_frames / rate,
                    "hgx_replace_segment_seconds": corrected_frames / rate}


def verify_all():
    catalog = historical_catalog()
    missions = {}
    clock_results = Counter()
    for key in sorted(catalog):
        mission, reel = key[2:].split("/")
        reports = list((HISTORICAL_OUT / mission / reel).glob("*/report.json"))
        if len(reports) != 1:
            raise ValueError(f"Expected one published report for {key}, found {len(reports)}")
        report = reports[0]
        source_file, = (STORE / "timings").glob(f"*/sources/{key}/{report.parent.name}/source.json")
        counts, totals = verify_source(source_file.parent, report)
        clock = json.loads(report.with_name("clock.json").read_bytes())
        clock_results["reels_with_validated_span"] += any(p["usable"] for p in clock["pieces"])
        clock_results["held_out"] += clock["test_anchors"]
        for method, stats in clock["test"].items():
            clock_results[method + "_predicted"] += stats["count"]
            clock_results[method + "_within_10s"] += stats["within_10s"]
        m = missions.setdefault(mission, {"counts": Counter(), "totals": Counter()})
        m["counts"].update(counts)
        m["totals"].update(totals)
    summary = json.loads((HISTORICAL_OUT / "summary.json").read_bytes())
    total_counts = sum((m["counts"] for m in missions.values()), Counter())
    if set(summary["sources"]) != catalog or total_counts != summary["counts"]:
        raise ValueError("Published summary disagrees with verified recordings")
    result = {"verified_recordings": len(catalog), "missions": missions, "counts": total_counts,
              "clock_evaluation": clock_results}
    atomic_write(HISTORICAL_OUT / "verification.json", json.dumps(result, indent=2).encode())
    print(json.dumps(result, indent=2))


def run_pilot(keys, output, prompt_addendum, recheck_keeps=False):
    """Replay selected published reels into a separate, auditable HGX run."""
    catalog = {r["key"] for r in rows(ROOT / "inputs/sg_runs/sources.tsv")}
    system = SYSTEM + "\n\n" + prompt_addendum if prompt_addendum else SYSTEM
    plans = []
    for key in dict.fromkeys(keys):
        if key not in catalog:
            raise ValueError(f"Unknown reel {key}. Use a key from inputs/sg_runs/sources.tsv.")
        mission, reel = key[2:].split("/")
        report, = (OUT / mission / reel).glob("*/report.json")
        source_file, = (STORE / "timings").glob(f"*/sources/{key}/{report.parent.name}/source.json")
        folder = source_file.parent
        ready = finished_source(folder)
        if ready is None:
            raise ValueError(f"Incomplete Whisper receipts for {key}")
        plans.append((key, folder, ready, output / mission / reel / folder.name / "report.json"))
    for key, folder, ready, report in plans:
        process(key, folder, *ready, out=output, system=system, recheck_keeps=recheck_keeps)
        counts, _ = verify_source(folder, report)
        print(f"{key}: {dict(counts)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 49), default=2, metavar="1-48")
    parser.add_argument("--verify", action="store_true", help="Audit the complete selected run against raw Whisper output")
    parser.add_argument("--pilot-reel", action="append", help="Replay a published reel by key, e.g. sg17/771-AAA")
    parser.add_argument("--pilot-output", type=Path, help="Separate directory for replay results")
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--prompt-addendum", type=Path, help="UTF-8 instructions to append for the pilot")
    policy.add_argument("--recheck-keeps", action="store_true", help="Second review of published keep decisions")
    args = parser.parse_args()
    if args.pilot_reel:
        if args.verify or not args.pilot_output:
            parser.error("--pilot-reel requires --pilot-output and cannot be used with --verify")
        output = args.pilot_output.resolve()
        if any(output.is_relative_to(root) or root.is_relative_to(output) for root in (OUT, BASELINE, HISTORICAL_OUT)):
            parser.error("--pilot-output must be outside the published HGX output directory")
        addendum = args.prompt_addendum.read_text(encoding="utf-8-sig").strip() if args.prompt_addendum else ""
        run_pilot(args.pilot_reel, output, addendum, args.recheck_keeps)
    elif args.pilot_output or args.prompt_addendum or args.recheck_keeps:
        parser.error("Pilot options require --pilot-reel")
    elif args.verify:
        verify_all()
    else:
        monitor(args.workers)
