"""Serve a local listening review that builds a human-verified Apollo answer key.

Random clips of each automatic label type are verified by ear until the type passes, fails, or is
too close to the wording target to settle within the listening budget (see label_check.py). The verified wording also becomes training labels.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from copy import copy
from datetime import datetime, timezone
from difflib import SequenceMatcher
from functools import lru_cache
import gzip
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import re
import sqlite3
import statistics
import sys
from threading import Event, Thread
import time
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # shared modules in scripts/
from build_dataset import NARA_RESULTS, audio_range, fingerprint, jsonl, nara_reports, replacement_originals
from review_audio import Mp3Cache, pcm16
from flight_corpus import in_flight
from snapshot_sources import ROOT, rows
from label_check import MAX_JUDGED, MIN_JUDGED, TARGET, TYPES, read_choices, summary, write_choice

ASSETS = Path(__file__).resolve().parent / "ui"
RUN = ROOT / "runs" / "sg"
ACCEPTED = ("reference_match", "hgx_replace", "hgx_keep")
UNUSABLE = {"cut_start": "Cut off at the start", "cut_end": "Cut off at the end",
            "overlap": "Overlapping speakers", "unclear_audio": "Too unclear to transcribe",
            "extra_start": "Unwanted audio at the start", "extra_end": "Unwanted audio at the end",
            "wrong_clip": "No speech or wrong clip", "other": "Other problem"}
SAMPLE_SEED = "apollo-verification-v1"
GATE = TARGET  # Share of a label type's clips whose wording must be exactly right.
LABEL_CHOICES = RUN / "label_choices.json"
MULTIWORD = ROOT / "dataset/candidates"
CATALOG = ROOT / "inputs/sg_runs/sources.tsv"
EXPORT_REPORT = ROOT / "dataset/historical/report.json"
EXPORT_COMMAND = "uv run python -Bu scripts/build_flight_training.py"


def make_clip(source, segment_id, start, end, status, text, original, review, candidate):
    clip_id = fingerprint([source["identity_id"], segment_id, start, end])
    clip = {"id": clip_id, "segment_id": segment_id, "mission": source["mission"],
            "reel": source["reel"], "collection": source["archive"],
            "source_identity": source["identity_id"], "source_sha256": source["content_sha256"],
            "sample_rate": source["sample_rate"], "start_frame": start, "end_frame": end,
            "candidate": candidate, "status": status, "text": text, "original": original,
            "hgx": review}
    clip["evidence"] = fingerprint(clip)
    return clip


def published_inputs(hgx_dir, nara_dir=NARA_RESULTS, missions=None):
    timings = {(path.parts[-4], path.parts[-3], path.parts[-2]): path
               for path in sorted((RUN / "timings").glob("*/sources/*/*/*/source.json"))}
    catalog = {row["key"]: row for row in rows(CATALOG)}
    inputs = []
    for path in sorted(hgx_dir.glob("*/*/*/report.json")):
        mission, reel, identity = path.parts[-4:-1]
        if missions is not None and mission not in missions:
            continue
        key = f"sg{mission}/{reel}"
        if key not in catalog:
            continue
        timing = timings[(f"sg{mission}", reel, identity)]
        source = json.loads(timing.read_bytes())["source"]
        inputs.append((path, timing, key, source, mission, reel, catalog[key]["feed"].replace("_", " "),
                       json.loads(path.read_bytes())))
    if (missions is None or "15" in missions) and (nara_dir / "verification.json").is_file():
        for reel, timing, path, source, report in nara_reports(nara_dir):
            inputs.append((path, timing, source["key"], source, "15", reel, "NARA", report))
    return inputs


class Startup:
    """Startup progress on stderr. A counter rewrites one line in a terminal."""
    def __init__(self):
        self.began = time.monotonic()
        self.live = sys.stderr.isatty()

    def step(self, message):
        print(f"[{time.monotonic() - self.began:6.1f}s] {message}", file=sys.stderr, flush=True)

    def count(self, label, done, total):
        if self.live:
            end = "\n" if done == total else ""
            print(f"\r[{time.monotonic() - self.began:6.1f}s] {label}: {done:,}/{total:,}",
                  end=end, file=sys.stderr, flush=True)
        elif done == total or done % 100 == 0:
            self.step(f"{label}: {done:,}/{total:,}")


def read_clips(inputs, capture=None, progress=None):
    sources, clips = {}, {}
    for done, (path, timing, key, source, mission, reel, archive, report) in enumerate(inputs, 1):
        if progress:
            progress(done, len(inputs))
        identity = source["identity_id"]
        data = path.with_name("segments.jsonl.gz").read_bytes()
        if (report["source"] != key or report["source_sha256"] != source["content_sha256"]
                or report["sha256"] != hashlib.sha256(data).hexdigest()):
            raise ValueError(f"HGX report and transcript disagree for {key}")
        source.update(mission=mission, reel=reel, archive=archive)
        sources[identity] = source
        segments = [json.loads(line) for line in gzip.decompress(data).splitlines()]
        originals = replacement_originals(segments, timing.parent)
        previous_end = 0
        for index, segment in enumerate(segments):
            following_start = segments[index + 1]["sf"] if index + 1 < len(segments) else source["frames"]
            interval = audio_range(segment, previous_end, following_start, source)
            if capture is not None:
                capture(segment, source, interval)
            previous_end = max(previous_end, segment["ef"])
            start, end = interval or (segment["sf"], segment["ef"])
            if not 0 <= start < end <= source["frames"]:
                continue
            review = segment["review"]
            status, text = review["status"], segment["text"]
            clip = make_clip(source, segment["id"], start, end, status, text,
                             originals.get(segment["id"], text), review,
                             interval is not None and status in ACCEPTED)
            if segment.get("clock_get") is not None:
                clip["clock_get"] = segment["clock_get"]
                del clip["evidence"]
                clip["evidence"] = fingerprint(clip)
            elif "clock_sha256" in report and "decision" in review:
                # Reused baseline judgments have identical evidence for listening reviews.
                decision_path = path.parent / "decisions" / (review["decision"] + ".json")
                prior = json.loads(decision_path.read_bytes()).get("baseline_key")
                if prior:
                    evidence = dict(clip, hgx=dict(review, decision=prior))
                    del evidence["evidence"]
                    clip["evidence"] = fingerprint(evidence)
            # Eligibility can change without changing the wording or recording a person heard.
            clip["candidate"] = (clip["candidate"] and "prelaunch" not in key
                                 and in_flight(mission, review.get("get"), (end-start)/source["sample_rate"]))
            clips[clip["id"]] = clip
    return sources, clips


def load_clips(hgx_dir, nara_dir=NARA_RESULTS):
    return read_clips(published_inputs(hgx_dir, nara_dir))


def word_tokens(text):
    """Lowercased words for exact-match and word error rate comparisons."""
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", text.casefold())


def word_errors(reference, hypothesis):
    """Word-level edit distance between two token lists."""
    previous = list(range(len(hypothesis) + 1))
    for i, ref in enumerate(reference, 1):
        current = [i]
        for j, hyp in enumerate(hypothesis, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ref != hyp)))
        previous = current
    return previous[-1]


def scoring_tokens(text):
    """Ignore standalone hesitations while keeping acknowledgments and other interjections."""
    text = re.sub(r"\b(uh|ah)[-‐‑– ]+(huh|oh|ha)\b", r"\1\2", text.casefold())
    text = re.sub(r"\buh[-‐‑–]uh\b", "uhuh", text)
    return [word for word in word_tokens(text) if word not in {"um", "uh", "ah"}]


def wilson(successes, total, z=1.96):
    if not total:
        return None
    p = successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return max(0.0, centre - half), min(1.0, centre + half)


def same_speech(left, right):
    """Whether two recognitions share at least half the words of the shorter one, in order."""
    a, b = word_tokens(left["original"]), word_tokens(right["original"])
    if not a or not b:
        return False
    shared = sum(block.size for block in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
    return shared * 2 >= min(len(a), len(b))


def repeated_transmissions(clips, reviewed=()):
    """IDs of candidate clips that repeat a transmission already represented by another recording.

    Copies are candidates matched to the same transcript line whose recognized words largely agree,
    on different recordings (overlapping reels, alternate tracks, Internet Archive and NARA). One copy
    is kept per transmission: an already reviewed clip, then a NARA copy, then the first in sample
    order. Reviewed clips are always kept so their reviews keep counting.
    """
    groups = defaultdict(list)
    for clip in clips:
        if clip["candidate"] and "line" in clip["hgx"]:
            groups[clip["mission"], clip["hgx"]["line"]].append(clip)
    repeated = set()
    for group in groups.values():
        kept = []
        for clip in sorted(group, key=lambda c: (c["id"] not in reviewed, c["collection"] != "NARA", sample_rank(c))):
            if clip["id"] not in reviewed and any(
                    other["source_identity"] != clip["source_identity"] and same_speech(clip, other) for other in kept):
                repeated.add(clip["id"])
            else:
                kept.append(clip)
    return repeated


def sample_rank(clip):
    """Stable random order. The first N clips of each mission form its verification sample."""
    return hashlib.sha256(f"{SAMPLE_SEED}:{clip['id']}".encode()).hexdigest()


def multiword_rows(folder=MULTIWORD):
    """Clips whose label came from HGX deciding two or three disputed words."""
    report = folder / "report.json"
    if not report.is_file():
        return []
    path = folder / json.loads(report.read_bytes())["manifest_sha256"] / "candidates.jsonl"
    return [r for r in map(json.loads, path.read_bytes().splitlines()) if r["method"] == "word_decisions"]


def apply_multiword(clips, multiword):
    """Give multiword clips their decided wording so the answer key can check them. Repeatable."""
    by_range = {(c["source_identity"], c["start_frame"], c["end_frame"]): c for c in clips.values()}
    for r in multiword:
        clip = by_range.get((r["source_identity"], r["sf"], r["ef"]))
        if clip is None or clip["source_sha256"] != r["source_sha256"]:
            continue
        clip.update(status="word_decisions", text=r["proposed_text"], candidate=True,
                    hgx=dict(clip["hgx"], status="word_decisions", get=r["get_seconds"], event_id=r["event_id"],
                             decision=r["decision"], edits=r["edits"], reference_text=r["reference"]))
        clip.pop("evidence", None)
        clip["evidence"] = fingerprint(clip)
    return clips


def label_counts(pairs):
    """Answer-key results per automatic label type from (clip, feedback) pairs.

    Only randomly sampled listens count. Wording is judged on verified clips without an audio flag,
    including older reviews saved before the page asked about the audio separately.
    """
    counts = defaultdict(Counter)
    for clip, feedback in pairs:
        if not feedback.get("sampled") or clip["status"] not in TYPES:
            continue
        state, text = review_state(clip, feedback)
        if state == "revisit":
            continue
        c = counts[clip["status"]]
        c["listened"] += 1
        assessment = audio_assessment(feedback)
        if assessment:
            c["audio_flagged"] += 1
        elif state == "verified":
            human, machine = scoring_tokens(text), scoring_tokens(clip["text"])
            c["judged"] += 1
            c["exact"] += human == machine
            c["machine_errors"] += word_errors(human, machine)
            c["whisper_errors"] += word_errors(human, scoring_tokens(clip["original"]))
            c["words"] += len(human)
    return {key: dict(value) for key, value in counts.items()}


def review_state(clip, feedback):
    """Map current and legacy reviews to verified text, unusable, or an old note to revisit."""
    outcome = feedback["outcome"]
    if outcome == "verified":
        return "verified", feedback["text"]
    if outcome in ("machine_correct", "correct"):
        return "verified", clip["text"].strip()
    if outcome in ("whisper_correct", "corrected"):
        return "verified", (feedback.get("correction") or clip["original"]).strip()
    if outcome == "unusable" or (outcome == "flagged" and feedback.get("issue") in UNUSABLE):
        return "unusable", None
    return "revisit", None  # Legacy "neither correct" and "flagged" notes need a transcript.


def audio_assessment(feedback):
    """Empty string = explicitly clean; None = not assessed; otherwise the saved reason."""
    if feedback.get("outcome") in ("unusable", "flagged") and feedback.get("issue") in UNUSABLE:
        return feedback["issue"]
    return feedback.get("audio_issue")


def db_connect(path):
    return closing(sqlite3.connect(path, timeout=10))


def prepare_db(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with db_connect(path) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS reviews (
                   clip_id TEXT, evidence TEXT, revision INTEGER, body TEXT,
                   PRIMARY KEY (clip_id, evidence))""")


class InputError(ValueError):
    pass


class Conflict(InputError):
    pass


def save_review(path, clip, data):
    if not isinstance(data, dict):
        raise InputError("Expected a review object.")
    if data.get("evidence") != clip["evidence"]:
        raise Conflict("This transcript changed. Reload the page to review the current version.")
    outcome, revision = data.get("outcome"), data.get("revision")
    text, issue, note = data.get("text", ""), data.get("issue", ""), data.get("note", "")
    if (outcome not in ("verified", "unusable") or type(revision) is not int or revision < 0
            or not all(isinstance(x, str) for x in (text, issue, note))
            or len(text) > 4000 or len(note) > 4000):
        raise InputError("Check the review fields.")
    text, note = " ".join(text.split()), note.strip()
    if outcome == "verified":
        if not word_tokens(text):
            raise InputError("Enter the words you heard, or mark the clip as unusable.")
        issue = ""
    elif issue not in UNUSABLE:
        raise InputError("Choose why the clip can't be used.")
    else:
        text = ""
    key = (clip["id"], clip["evidence"])
    with db_connect(path) as db, db:
        db.execute("BEGIN IMMEDIATE")
        current = db.execute("SELECT revision, body FROM reviews WHERE clip_id=? AND evidence=?", key).fetchone()
        audio_issue = data.get("audio_issue", audio_assessment(json.loads(current[1])["feedback"]) if current else None)
        if outcome == "unusable":
            audio_issue = issue
        elif audio_issue is not None and (not isinstance(audio_issue, str) or
                                           (audio_issue != "" and audio_issue not in UNUSABLE)):
            raise InputError("Choose a valid clip audio assessment.")
        if (current[0] if current else 0) != revision:
            raise Conflict("This review changed in another tab. Reload the clip before saving.")
        # This page only offers unreviewed clips from the random sample, so a first save is a random
        # draw. Clips first reviewed in the earlier per-reel diagnostic queue keep sampled=False.
        sampled = (json.loads(current[1])["feedback"].get("sampled", False) if current
                   else "timing_repair" not in clip and clip["candidate"] and data.get("origin", "sample") == "sample")
        review = {"outcome": outcome, "text": text, "issue": issue, "audio_issue": audio_issue, "note": note, "sampled": sampled,
                  "edited": outcome == "verified" and word_tokens(text) != word_tokens(clip["text"]),
                  "revision": revision + 1, "saved_at": datetime.now(timezone.utc).isoformat()}
        value = {**clip, "feedback": review}
        db.execute("""INSERT INTO reviews VALUES (?,?,?,?)
                      ON CONFLICT (clip_id, evidence) DO UPDATE SET
                      revision=excluded.revision, body=excluded.body""",
                   (*key, revision + 1, json.dumps(value, ensure_ascii=False)))
    return review


@lru_cache(maxsize=24)
def audio_bytes(path, rate, frames, channels, mix, container, size, stream, start, end):
    from audio_sources import Reader, Source

    if size and Path(path).stat().st_size != size:
        raise ValueError("Archive size changed")
    source = Source("", "", "", path, rate, frames, channels, mix, stream, container)
    reader = Reader(source)
    if reader.layout:
        layout = reader.layout
        actual_frames = min(layout.frames, (Path(path).stat().st_size - layout.data_offset) // layout.block)
        if (layout.rate, actual_frames, layout.channels) != (rate, frames, channels):
            raise ValueError("Archive WAV layout changed")
    samples, _ = reader.read(start, end)
    if len(samples) != end - start:
        raise ValueError("Invalid or incomplete audio read")
    return wav_bytes(pcm16(samples), rate)


def wav_bytes(pcm, rate):
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return output.getvalue()


def audio_bounds(clip, source, context):
    padding = 2 * source["sample_rate"] if context else 0
    return max(0, clip["start_frame"] - padding), min(source["frames"], clip["end_frame"] + padding)


class ReviewServer(ThreadingHTTPServer):
    def __init__(self, port, database, sources, clips, mp3_cache, missions, target,
                 multiword=(), choices=LABEL_CHOICES):
        self.database = database
        self.mp3_cache, self.missions, self.target = mp3_cache, missions, target
        self.multiword, self.choices = multiword, choices
        self.set_index(sources, clips)
        super().__init__(("127.0.0.1", port), ReviewHandler)

    def set_index(self, sources, clips):
        from timing_repairs import LEDGER, load_approvals
        apply_multiword(clips, self.multiword)
        self.sources, self.clips = sources, clips
        self.approvals, self.approvals_sha = load_approvals(LEDGER)
        self.original_for_cut = {
            fingerprint([r["source_identity"], r["segment"], *r["proposed_frames"]]): key
            for key, r in self.approvals.items() if key in clips}
        self.timing_holds = set()
        holds_path = EXPORT_REPORT.with_name("machine_holds.jsonl")
        if holds_path.is_file():
            for line in holds_path.read_bytes().splitlines():
                held = json.loads(line)
                if held["reason"] == "ctc_gap_across_speech_windows":
                    self.timing_holds.add((held["asr_identity"], held["segment"], held["start_frame"], held["end_frame"]))
        self.recordings = defaultdict(list)
        for c in clips.values():
            self.recordings[c["source_identity"]].append(c)
        with db_connect(self.database) as db:
            reviewed = {clip_id for clip_id, evidence in db.execute("SELECT clip_id, evidence FROM reviews")
                        if clip_id in clips and clips[clip_id]["evidence"] == evidence}
        self.repeated = repeated_transmissions(clips.values(), reviewed)
        self.ranked = {mission: sorted((clip for clip in clips.values()
                                        if clip["candidate"] and clip["mission"] == mission
                                        and (clip["id"] in reviewed or
                                             (clip["source_identity"], clip["segment_id"], clip["start_frame"],
                                              clip["end_frame"]) not in self.timing_holds)
                                        and clip["id"] not in self.repeated), key=sample_rank)
                       for mission in self.missions}
        self.in_scope = {clip["id"] for ranked in self.ranked.values() for clip in ranked}
        # Each label type's random queue, across missions.
        self.by_type = {key: sorted((self.clips[i] for i in self.in_scope if self.clips[i]["status"] == key),
                                    key=sample_rank) for key in TYPES}
        self.coverage = defaultdict(lambda: [0, 0])
        for r in self.library():
            count = self.coverage[r["mission"]]
            count[0] += r["identity"] is not None
            count[1] += 1

    def playback_clip(self, key):
        from timing_repairs import matches_review, review_cut
        original_id = self.original_for_cut.get(key, key)
        clip = self.clips.get(original_id)
        repair = self.approvals.get(original_id)
        if clip and repair and clip["evidence"] == repair["review_evidence"]:
            with db_connect(self.database) as db:
                row = db.execute("SELECT body FROM reviews WHERE clip_id=? ORDER BY "
                                 "json_extract(body, '$.feedback.saved_at') DESC LIMIT 1", (original_id,)).fetchone()
            if row:
                saved = json.loads(row[0])
                if matches_review(repair, saved):
                    return review_cut(repair, saved, self.sources[clip["source_identity"]])
        return clip if key == original_id else None

    def watch(self, directory, nara, known, stopped):
        from timing_repairs import LEDGER
        # Swap the complete index between requests. A save or audio request keeps its own snapshot.
        previous_files = None
        while not stopped.wait(30):
            try:
                paths = [p for p in directory.glob("*/*/*/report.json") if p.parts[-4] in self.missions]
                paths.extend((CATALOG, LEDGER))
                if EXPORT_REPORT.exists():
                    paths.append(EXPORT_REPORT)
                if (nara / "verification.json").is_file():
                    paths.append(nara / "verification.json")
                files = {p: p.stat().st_mtime_ns for p in paths}
                if previous_files == files:
                    continue
                inputs = published_inputs(directory, nara, self.missions)
                stamps = {i[0]: i[-1]["signature"] for i in inputs}
                if (previous_files is None and stamps == known
                        and self.approvals_sha == hashlib.sha256(LEDGER.read_bytes()).hexdigest()):
                    previous_files = files
                    continue
                old = getattr(self, "snapshot", self)
                unchanged = {i[3]["identity_id"] for i in inputs if known.get(i[0]) == stamps[i[0]]}
                sources, clips = read_clips([i for i in inputs if i[3]["identity_id"] not in unchanged])
                sources.update((k,v) for k,v in old.sources.items() if k in unchanged)
                clips.update((k,v) for k,v in old.clips.items() if v["source_identity"] in unchanged)
                updated = copy(self)
                updated.__dict__.pop("snapshot", None)
                updated.set_index(sources, clips)
                self.snapshot, known, previous_files = updated, stamps, files
                print(f"Loaded {len(sources)} published recordings.", flush=True)
            except (OSError, ValueError, KeyError) as exc:
                print(f"Refresh deferred: {exc}", file=sys.stderr, flush=True)

    def library(self):
        published = {s["key"]: s for s in self.sources.values()}
        catalog = {r["key"]: (r["mission"], r["feed"].replace("_", " ")) for r in rows(CATALOG)
                   if r["mission"] in self.missions}
        catalog.update((key, (s["mission"], s["archive"])) for key, s in published.items())
        return [{"key": key, "mission": m, "feed": feed,
                 "identity": published[key]["identity_id"] if key in published else None,
                 "segments": len(self.recordings[published[key]["identity_id"]]) if key in published else 0}
                for key, (m, feed) in catalog.items()]

    def browse(self, query):
        identity = query.get("source", [""])[0]
        mission = query.get("mission", [""])[0]
        if identity and identity not in self.sources:
            raise InputError("Choose a published recording.")
        if mission and mission not in self.missions:
            raise InputError("Choose a mission in this library.")
        search = query.get("q", [""])[0].casefold()
        status = query.get("status", [""])[0]
        offset = max(0, int(query.get("offset", [0])[0]))
        feedback = self.reviews()
        selected = [self.sources[identity]] if identity else self.sources.values()
        items, statuses, total = [], set(), 0
        for source in sorted(selected, key=lambda s: (int(s["mission"]), s["key"])):
            if mission and source["mission"] != mission:
                continue
            for c in self.recordings[source["identity_id"]]:
                statuses.add(c["status"])
                if status and c["status"] != status:
                    continue
                state, human = review_state(c, feedback[c["id"]]) if c["id"] in feedback else (None, None)
                if search and not any(search in t.casefold() for t in (c["text"], c["original"], human or "")):
                    continue
                if offset <= total < offset + 50:
                    if c["id"] in self.approvals:
                        detail = self.clip_detail(self.playback_clip(c["id"]))
                        c, state, human = detail, detail["state"], detail["verified_text"]
                    items.append({"id": c["id"], "text": human or c["text"], "status": c["status"],
                                  "review_state": state, "seconds": c["start_frame"]/c["sample_rate"],
                                  "mission": c["mission"], "reel": c["reel"], "collection": c["collection"]})
                total += 1
        return {"total": total, "items": items, "statuses": sorted(statuses)}

    def reviews(self):
        """Reviews saved against the transcript version currently loaded."""
        found = {}
        with db_connect(self.database) as db:
            for clip_id, evidence, body in db.execute("SELECT clip_id, evidence, body FROM reviews"):
                clip = self.clips.get(clip_id)
                if clip and clip["evidence"] == evidence:
                    found[clip_id] = json.loads(body)["feedback"]
        return found

    def label_types(self, reviews=None):
        """Answer-key result for each automatic label type, with the listener's training choice."""
        reviews = self.reviews() if reviews is None else reviews
        counts = label_counts((self.clips[i], f) for i, f in reviews.items() if i in self.in_scope)
        rows = summary(counts, read_choices(self.choices), GATE)
        for row in rows:
            row["pool"] = len(self.by_type[row["type"]])
            row["machine_wer"] = row["machine_errors"] / row["words"] if row.get("words") else None
            row["whisper_wer"] = row["whisper_errors"] / row["words"] if row.get("words") else None
        return rows

    def progress(self, query):
        reviews = self.reviews()
        scoped = {i: f for i, f in reviews.items() if i in self.in_scope}
        audio_flags = Counter()
        seconds = handpicked = 0.0
        for clip_id, feedback in scoped.items():
            clip = self.clips[clip_id]
            state, _ = review_state(clip, feedback)
            assessment = audio_assessment(feedback)
            if not feedback.get("sampled"):
                handpicked += 1
            if assessment:
                audio_flags[assessment] += 1
            elif state == "verified":
                seconds += (clip["end_frame"] - clip["start_frame"]) / clip["sample_rate"]
        saved = sorted(feedback["saved_at"] for feedback in reviews.values())
        gaps = []
        for left, right in zip(saved, saved[1:]):
            gap = (datetime.fromisoformat(right) - datetime.fromisoformat(left)).total_seconds()
            if 0 < gap <= 300:
                gaps.append(gap)
        types = self.label_types(reviews)
        return {
            "gate": GATE, "types": types, "done": len(scoped), "verified_seconds": seconds,
            "handpicked": int(handpicked), "audio_flags": dict(audio_flags),
            "seconds_per_clip": statistics.median(gaps) if len(gaps) >= 3 else None,
            "decided": all(row["state"] != "measuring" for row in types),
            "recordings": sum(v[1] for v in self.coverage.values()),
            "published": sum(v[0] for v in self.coverage.values()),
            "recent": self.recent(reviews),
            "min_judged": MIN_JUDGED, "max_judged": MAX_JUDGED,
            "export": self.export_status(saved[-1] if saved else None),
        }

    def export_status(self, last_saved):
        """Whether the training export includes the latest reviews and label-type choices."""
        try:
            built = datetime.fromtimestamp(EXPORT_REPORT.stat().st_mtime, timezone.utc)
            report = json.loads(EXPORT_REPORT.read_bytes())
        except (OSError, ValueError):
            return {"built_at": None, "stale": True, "command": EXPORT_COMMAND}
        changed = [datetime.fromisoformat(last_saved)] if last_saved else []
        with db_connect(self.database) as db:
            latest = db.execute("SELECT max(json_extract(body, '$.feedback.saved_at')) FROM reviews "
                                "WHERE json_extract(body, '$.timing_repair') IS NOT NULL").fetchone()[0]
        if latest:
            changed.append(datetime.fromisoformat(latest))
        if Path(self.choices).is_file():
            changed.append(datetime.fromtimestamp(Path(self.choices).stat().st_mtime, timezone.utc))
        return {"built_at": built.isoformat(), "stale": any(t > built for t in changed),
                "command": EXPORT_COMMAND, "train": report.get("splits", {}).get("train"),
                "human_verified": report.get("human_verified"),
                "left_out": report.get("label_types_left_out")}

    def recent(self, reviews, limit=12):
        items = []
        entries = {key: (self.clips[key], feedback) for key, feedback in reviews.items()}
        for key in self.approvals.keys() & reviews.keys():
            cut = self.playback_clip(key)
            if "timing_repair" in cut:
                entries[key] = cut, self.clip_detail(cut)["feedback"]
        for clip, feedback in sorted(entries.values(), key=lambda item: item[1]["saved_at"], reverse=True)[:limit]:
            state, text = review_state(clip, feedback)
            items.append({"id": clip["id"], "mission": clip["mission"], "reel": clip["reel"], "state": state,
                          "audio_issue": audio_assessment(feedback),
                          "text": text if state == "verified" else UNUSABLE.get(feedback.get("issue"),
                                                                                feedback.get("note", "")),
                          "edited": state == "verified" and word_tokens(text) != word_tokens(clip["text"])})
        return items

    def next_clips(self, query):
        """The clip to review now, then a few upcoming clips to prepare in the background.

        Listening goes to the label type with the fewest judged clips that still lacks a result.
        With more=1, every label type stays open so corrections can continue. With type=<label type>,
        listening stays on that type's random queue whatever its result.
        """
        reviews = self.reviews()
        skip = set(query.get("skip", [])[:500])
        revisit = sorted((self.clips[i] for i, f in reviews.items() if i in self.in_scope and i not in skip
                          and review_state(self.clips[i], f)[0] == "revisit"), key=lambda c: reviews[c["id"]]["saved_at"])
        rows = self.label_types(reviews)
        keep_going = query.get("more") == ["1"]
        focus = query.get("type", [""])[0]
        if focus and focus not in TYPES:
            raise InputError("Choose a label type.")
        open_types = {row["type"]: row["judged"] for row in rows
                      if row["pool"] and (row["type"] == focus if focus
                                          else keep_going or row["state"] == "measuring")}
        pending = {key: (c for c in self.by_type[key] if c["id"] not in reviews and c["id"] not in skip)
                   for key in open_types}
        window = {key: [] for key in open_types}
        last = self.clips.get(query.get("last", [""])[0])
        source = last and last["source_identity"]
        order = []
        while len(order) < 4:
            if revisit:
                order.append(revisit.pop(0))
                continue
            for key in window:
                while len(window[key]) < 8 and (clip := next(pending[key], None)):
                    window[key].append(clip)
            open_now = [key for key in window if window[key]]
            if not open_now:
                break
            key = min(open_now, key=lambda k: (open_types[k], list(TYPES).index(k)))
            # Within the next few random clips, stay on the same recording so one MP3 decode serves several.
            clip = next((c for c in window[key] if c["source_identity"] == source), window[key][0])
            window[key].remove(clip)
            open_types[key] += 1
            source = clip["source_identity"]
            order.append(clip)
        return {"items": [{"id": clip["id"], "mp3": self.sources[clip["source_identity"]]["container"] == "mp3"}
                          for clip in order]}

    def clip_detail(self, clip):
        with db_connect(self.database) as db:
            row = db.execute("SELECT body FROM reviews WHERE clip_id=? AND evidence=?",
                             (clip["id"], clip["evidence"])).fetchone()
        feedback = json.loads(row[0])["feedback"] if row else None
        if not feedback and "timing_repair" in clip:
            feedback = dict(outcome="verified", text=clip["text"], audio_issue="", sampled=False,
                            revision=0, saved_at=clip["reviewed_at"])
        state, text = review_state(clip, feedback) if feedback else (None, None)
        return {**clip, "feedback": feedback, "state": state, "verified_text": text}

    def verified_manifest(self):
        """Human-verified clips in the training_data.ApolloDataset manifest format.

        Only accepted clips from the selected missions are exported. Diagnostic segments reviewed in the
        earlier queue and repeated copies of a transmission are excluded.
        """
        records = []
        for clip_id, feedback in self.reviews().items():
            if clip_id not in self.in_scope:
                continue
            clip = self.clips[clip_id]
            if clip_id in self.approvals:
                detail = self.clip_detail(self.playback_clip(clip_id))
                clip, clip_id, feedback = detail, detail["id"], detail["feedback"]
            state, text = review_state(clip, feedback)
            if state != "verified" or audio_assessment(feedback):
                continue
            source = self.sources[clip["source_identity"]]
            record = {"id": clip_id, "split": "human_verified", "mission": clip["mission"], "reel": clip["reel"],
                      "collection": clip["collection"], "segment_id": clip["segment_id"],
                      "audio_file": source["path"], "container": source["container"],
                      "sample_rate": clip["sample_rate"], "channels": source["source_channels"],
                      "mix": source["mix"], "source_frames": source["frames"],
                      "source_sha256": clip["source_sha256"], "start_frame": clip["start_frame"],
                      "end_frame": clip["end_frame"], "text": text, "machine_text": clip["text"].strip(),
                      "asr_text": clip["original"].strip(), "machine_status": clip["status"],
                      "label_method": "human_corrected" if word_tokens(text) != word_tokens(clip["text"])
                      else "human_verified", "reviewed_at": feedback["saved_at"]}
            if source.get("size"):
                record["source_size"] = source["size"]
            if "timing_repair" in clip:
                record["timing_repair"] = clip["timing_repair"]
            records.append(record)
        records.sort(key=lambda r: (r["mission"], r["reel"], r["start_frame"]))
        return jsonl(records)


class ReviewHandler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.server = getattr(self.server, "snapshot", self.server)

    def reply(self, kind, data, status=HTTPStatus.OK, headers=None):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def json_reply(self, value, status=HTTPStatus.OK):
        self.reply("application/json; charset=utf-8", json.dumps(value, ensure_ascii=False).encode("utf-8"), status)

    def local_host(self):
        host = self.headers.get("Host")
        port = self.server.server_port
        return host in (f"127.0.0.1:{port}", f"localhost:{port}")

    def do_GET(self):
        if not self.local_host():
            self.json_reply({"error": "Open the local review URL."}, HTTPStatus.FORBIDDEN)
            return
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        assets = {"/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"),
                  "/app.js": ("app.js", "text/javascript"), "/recordings": ("recordings.html", "text/html"),
                  "/recordings.js": ("recordings.js", "text/javascript"),
                  "/waveform.js": ("waveform.js", "text/javascript")}
        # Older bookmarks for the retired spot-check pages open the answer key.
        for old in ("/sample", "/candidates", "/multiword", "/historical-multiword"):
            assets[old] = assets["/"]
        try:
            if url.path in assets:
                name, mime = assets[url.path]
                self.reply(f"{mime}; charset=utf-8", (ASSETS / name).read_bytes())
                return
            if url.path == "/api/label-types":
                self.json_reply(self.server.label_types())
                return
            if url.path == "/api/recordings":
                self.json_reply(self.server.library())
                return
            if url.path == "/api/segments":
                self.json_reply(self.server.browse(query))
                return
            if url.path == "/api/progress":
                self.json_reply(self.server.progress(query))
                return
            if url.path == "/api/next":
                self.json_reply(self.server.next_clips(query))
                return
            if url.path == "/api/verified.jsonl":
                self.reply("application/x-ndjson", self.server.verified_manifest(),
                           headers={"Content-Disposition": 'attachment; filename="apollo-human-verified.jsonl"'})
                return
            if url.path == "/api/feedback.jsonl":
                with db_connect(self.server.database) as db:
                    feedback = [json.loads(body) for body, in db.execute(
                        "SELECT body FROM reviews ORDER BY clip_id,evidence")]
                self.reply("application/x-ndjson", jsonl(feedback),
                           headers={"Content-Disposition": 'attachment; filename="apollo-listening-feedback.jsonl"'})
                return
            resource, _, key = url.path.rpartition("/")
            clip = self.server.playback_clip(key)
            if clip and resource == "/api/clip":
                self.json_reply(self.server.clip_detail(clip))
                return
            if clip and resource == "/api/audio":
                self.send_audio(clip, query)
                return
            if clip and resource == "/api/preload":
                source = self.server.sources[clip["source_identity"]]
                if source["container"] == "mp3":
                    self.preload_mp3(clip, source, query)
                self.reply("text/plain", b"", HTTPStatus.NO_CONTENT)
                return
            self.json_reply({"error": "Item not found."}, HTTPStatus.NOT_FOUND)
        except ValueError as error:
            self.json_reply({"error": f"Invalid request. {error}"}, HTTPStatus.BAD_REQUEST)

    def preload_mp3(self, clip, source, query):
        ranges = [audio_bounds(clip, source, True)]
        for clip_id in query.get("clip", [])[:self.server.mp3_cache.MAX_BATCH - 1]:
            other = self.server.playback_clip(clip_id)
            if other and other["source_identity"] == clip["source_identity"]:
                ranges.append(audio_bounds(other, source, True))
        self.server.mp3_cache.preload(source, ranges)
        return ranges[0]

    def send_audio(self, clip, query):
        source = self.server.sources[clip["source_identity"]]
        rate, frames = source["sample_rate"], source["frames"]
        context = query.get("context") == ["1"]
        start, end = audio_bounds(clip, source, context)
        try:
            pcm = None
            if source["container"] == "mp3":
                bounds = self.preload_mp3(clip, source, query)
                pcm = self.server.mp3_cache.read(source, bounds, start, end)
            data = wav_bytes(pcm, rate) if pcm is not None else audio_bytes(
                source["path"], rate, frames, source["source_channels"], source["mix"],
                source["container"], source.get("size", 0), source.get("stream", 0), start, end)
        except Exception as error:
            self.log_error("Audio read failed for %s: %s", clip["segment_id"], error)
            self.json_reply({"error": "Audio could not be read. Check the archive connection and try again."},
                            HTTPStatus.SERVICE_UNAVAILABLE)
            return
        self.reply("audio/wav", data, headers={"X-Audio-Start-Frame": str(start)})

    def do_PUT(self):
        if not self.local_host() or self.headers.get("Origin") != f"http://{self.headers.get('Host')}":
            self.json_reply({"error": "Save from the local review page."}, HTTPStatus.FORBIDDEN)
            return
        resource, _, key = urlsplit(self.path).path.rpartition("/")
        if resource == "/api/label-types":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1000 or self.headers.get_content_type() != "application/json":
                    raise ValueError("Send a JSON choice")
                write_choice(self.server.choices, key, json.loads(self.rfile.read(length)).get("choice"))
                self.json_reply(self.server.label_types())
            except (ValueError, AttributeError) as error:
                self.json_reply({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            return
        clip = self.server.playback_clip(key)
        if resource != "/api/clip" or not clip:
            self.json_reply({"error": "Clip not found."}, HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 60000 or self.headers.get_content_type() != "application/json":
                raise InputError("Send a JSON review.")
            review = save_review(self.server.database, clip, json.loads(self.rfile.read(length)))
        except Conflict as error:
            self.json_reply({"error": str(error)}, HTTPStatus.CONFLICT)
        except ValueError as error:
            self.json_reply({"error": str(error)}, HTTPStatus.BAD_REQUEST)
        else:
            self.json_reply(review)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--database", type=Path, default=RUN / "listening_reviews.sqlite3")
    current = RUN / "hgx-drift"
    parser.add_argument("--hgx-dir", type=Path, default=current)
    missions = ",".join(sorted({row["mission"] for row in rows(CATALOG)}, key=int))
    parser.add_argument("--missions", default=missions, help="Comma-separated missions to verify")
    args = parser.parse_args()
    missions = [m.strip() for m in args.missions.split(",") if m.strip()]
    engine = ROOT.parent / "Apollo_15" / "scripts" / "00_common"
    if not (engine / "audio_sources.py").is_file():
        parser.error(f"The Apollo 15 audio reader is missing at {engine}")
    sys.path.insert(0, str(engine))
    startup = Startup()
    nara = NARA_RESULTS if args.hgx_dir in (current, RUN / "hgx") else args.hgx_dir / "hgx-nara"
    startup.step(f"Finding published recordings for Apollo {', '.join(missions)}...")
    inputs = published_inputs(args.hgx_dir, nara, missions)
    startup.step(f"Reading transcripts from {len(inputs):,} recordings...")
    sources, clips = read_clips(inputs, progress=lambda done, total: startup.count("Recordings read", done, total))
    startup.step(f"Indexed {len(clips):,} clips")
    multiword = multiword_rows() if args.hgx_dir == current else []
    startup.step(f"Adding {len(multiword):,} multiword clips to the answer key")
    prepare_db(args.database)
    with TemporaryDirectory(prefix="apollo-review-audio-", ignore_cleanup_errors=True) as cache_directory:
        cache = Mp3Cache(cache_directory)
        try:
            startup.step("Building the answer-key sample and recording library...")
            with ReviewServer(args.port, args.database, sources, clips, cache, missions, None,
                              multiword) as server:
                stopped = Event()
                watcher = Thread(target=server.watch, args=(args.hgx_dir, nara,
                                 {i[0]: i[-1]["signature"] for i in inputs}, stopped), daemon=True)
                watcher.start()
                startup.step("Ready")
                print(f"Verification review at http://127.0.0.1:{server.server_port}/ "
                      f"(Apollo {', '.join(missions)})", flush=True)
                try:
                    server.serve_forever()
                finally:
                    stopped.set()
        except KeyboardInterrupt:
            pass
        finally:
            cache.close()


if __name__ == "__main__":
    main()
