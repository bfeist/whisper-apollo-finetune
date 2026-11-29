"""Serve a local listening review that builds a human-verified Apollo answer key.

A fixed random sample of accepted clips per mission is verified by ear. The result measures how
often the automatic labels are right and supplies held-out labels for scoring fine-tuned models.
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
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit
import wave

from build_dataset import NARA_RESULTS, audio_range, fingerprint, jsonl, nara_reports, replacement_originals
from review_audio import Mp3Cache, pcm16
from flight_corpus import in_flight
from snapshot_sources import ROOT, rows

ASSETS = ROOT / "review_ui"
RUN = ROOT / "runs" / "sg"
ACCEPTED = ("reference_match", "hgx_replace", "hgx_keep")
UNUSABLE = {"cut_start": "Cut off at the start", "cut_end": "Cut off at the end",
            "overlap": "Overlapping speakers", "unclear_audio": "Too unclear to transcribe",
            "extra_start": "Unwanted audio at the start", "extra_end": "Unwanted audio at the end",
            "wrong_clip": "No speech or wrong clip", "other": "Other problem"}
SAMPLE_SEED = "apollo-verification-v1"
GATE = 0.95  # Proposed pilot gate: share of accepted clips whose label is exactly right.
CATALOG = ROOT / "inputs/sg_runs/sources.tsv"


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


def read_clips(inputs):
    sources, clips = {}, {}
    for path, timing, key, source, mission, reel, archive, report in inputs:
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
                   else clip["candidate"] and data.get("origin", "sample") == "sample")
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
    def __init__(self, port, database, sources, clips, mp3_cache, missions, target):
        self.database = database
        self.mp3_cache, self.missions, self.target = mp3_cache, missions, target
        self.set_index(sources, clips)
        super().__init__(("127.0.0.1", port), ReviewHandler)

    def set_index(self, sources, clips):
        self.sources, self.clips = sources, clips
        self.recordings = defaultdict(list)
        for c in clips.values():
            self.recordings[c["source_identity"]].append(c)
        with db_connect(self.database) as db:
            reviewed = {clip_id for clip_id, evidence in db.execute("SELECT clip_id, evidence FROM reviews")
                        if clip_id in clips and clips[clip_id]["evidence"] == evidence}
        self.repeated = repeated_transmissions(clips.values(), reviewed)
        self.ranked = {mission: sorted((clip for clip in clips.values()
                                        if clip["candidate"] and clip["mission"] == mission
                                        and clip["id"] not in self.repeated), key=sample_rank)
                       for mission in self.missions}
        self.in_scope = {clip["id"] for ranked in self.ranked.values() for clip in ranked}
        self.coverage = defaultdict(lambda: [0, 0])
        for r in self.library():
            count = self.coverage[r["mission"]]
            count[0] += r["identity"] is not None
            count[1] += 1

    def watch(self, directory, nara, known, stopped):
        # Swap the complete index between requests. A save or audio request keeps its own snapshot.
        previous_files = None
        while not stopped.wait(30):
            try:
                paths = [p for p in directory.glob("*/*/*/report.json") if p.parts[-4] in self.missions]
                paths.append(CATALOG)
                if (nara / "verification.json").is_file():
                    paths.append(nara / "verification.json")
                files = {p: p.stat().st_mtime_ns for p in paths}
                if previous_files == files:
                    continue
                inputs = published_inputs(directory, nara, self.missions)
                stamps = {i[0]: i[-1]["signature"] for i in inputs}
                if previous_files is None and stamps == known:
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

    def target_size(self, query):
        try:
            target = int(query.get("target", [self.target])[0])
        except ValueError:
            raise InputError("Invalid target.") from None
        if not 1 <= target <= 5000:
            raise InputError("The target must be between 1 and 5000 clips per mission.")
        return target

    def plan(self, reviews, target):
        """Each mission's sample: everything already reviewed, topped up in random order to the target."""
        plan = {}
        for mission, ranked in self.ranked.items():
            reviewed = [clip for clip in ranked if clip["id"] in reviews]
            pending = [clip for clip in ranked if clip["id"] not in reviews][:max(0, target - len(reviewed))]
            plan[mission] = {"reviewed": reviewed, "pending": pending}
        return plan

    def progress(self, query):
        target = self.target_size(query)
        reviews = self.reviews()
        plan = self.plan(reviews, target)
        missions, totals = [], defaultdict(float)
        # Wording scores use only sampled, explicitly clean clips.
        matches = judged = handpicked = machine_errors = whisper_errors = words = 0
        by_status = defaultdict(lambda: [0, 0])
        audio_flags = Counter()
        clean = legacy = legacy_exact = 0
        for mission, part in plan.items():
            counts = defaultdict(float)
            for clip in part["reviewed"]:
                feedback = reviews[clip["id"]]
                state, text = review_state(clip, feedback)
                counts[state] += 1
                if state == "revisit":
                    continue
                counts["done"] += 1
                human = scoring_tokens(text or "")
                machine = scoring_tokens(clip["text"])
                exact = state == "verified" and human == machine
                if feedback.get("sampled"):
                    judged += 1
                    assessment = audio_assessment(feedback)
                    if assessment:
                        audio_flags[assessment] += 1
                    elif state == "verified" and assessment == "":
                        clean += 1
                        matches += exact
                        by_status[clip["status"]][0] += exact
                        by_status[clip["status"]][1] += 1
                        machine_errors += word_errors(human, machine)
                        whisper_errors += word_errors(human, scoring_tokens(clip["original"]))
                        words += len(human)
                    elif state == "verified":
                        legacy += 1
                        legacy_exact += exact
                else:
                    handpicked += 1
                if audio_assessment(feedback):
                    counts["audio_flagged"] += 1
                if state == "unusable":
                    continue
                if not audio_assessment(feedback):
                    counts["seconds"] += (clip["end_frame"] - clip["start_frame"]) / clip["sample_rate"]
                counts["corrected"] += not exact
            pool = self.ranked[mission]
            size = len(part["reviewed"]) + len(part["pending"])
            missions.append({"mission": mission, "target": size, "done": int(counts["done"]),
                             "published": self.coverage[mission][0], "recordings": self.coverage[mission][1],
                             "verified": int(counts["verified"]), "corrected": int(counts["corrected"]),
                             "unusable": int(counts["unusable"]), "revisit": int(counts["revisit"]),
                             "audio_flagged": int(counts["audio_flagged"]),
                             "seconds": counts["seconds"], "pool": len(pool),
                             "pool_hours": sum((c["end_frame"] - c["start_frame"]) / c["sample_rate"]
                                               for c in pool) / 3600})
            for key in ("target", "done", "seconds"):
                totals[key] += missions[-1][key]
        saved = sorted(feedback["saved_at"] for feedback in reviews.values())
        gaps = []
        for left, right in zip(saved, saved[1:]):
            gap = (datetime.fromisoformat(right) - datetime.fromisoformat(left)).total_seconds()
            if 0 < gap <= 300:
                gaps.append(gap)
        pace = statistics.median(gaps) if len(gaps) >= 3 else None
        remaining = int(totals["target"] - totals["done"])
        interval = wilson(matches, clean)
        return {
            "target_per_mission": target, "default_target": self.target, "gate": GATE,
            "missions": missions, "done": int(totals["done"]), "total": int(totals["target"]),
            "remaining": remaining, "verified_seconds": totals["seconds"],
            "seconds_per_clip": pace, "eta_seconds": pace * remaining if pace else None,
            "quality": {"judged": clean, "exact": matches, "handpicked": handpicked,
                        "audio_judged": judged, "audio_clean": clean, "audio_flags": dict(audio_flags),
                        "audio_unknown": judged - clean - sum(audio_flags.values()),
                        "legacy_usable": legacy, "legacy_exact": legacy_exact,
                        "ignores_hesitations": True,
                        "interval": interval, "machine_wer": machine_errors / words if words else None,
                        "whisper_wer": whisper_errors / words if words else None,
                        "by_status": {status: {"exact": exact, "judged": total}
                                      for status, (exact, total) in sorted(by_status.items())}},
            "recent": self.recent(reviews),
        }

    def recent(self, reviews, limit=12):
        items = []
        for clip_id, feedback in sorted(reviews.items(), key=lambda item: item[1]["saved_at"], reverse=True):
            clip = self.clips[clip_id]
            state, text = review_state(clip, feedback)
            items.append({"id": clip_id, "mission": clip["mission"], "reel": clip["reel"], "state": state,
                          "audio_issue": audio_assessment(feedback),
                          "text": text if state == "verified" else UNUSABLE.get(feedback.get("issue"),
                                                                                feedback.get("note", "")),
                          "edited": state == "verified" and word_tokens(text) != word_tokens(clip["text"])})
            if len(items) == limit:
                break
        return items

    def next_clips(self, query):
        """The clip to review now, then a few upcoming clips to prepare in the background."""
        target = self.target_size(query)
        reviews = self.reviews()
        skip = set(query.get("skip", [])[:500])
        plan = self.plan(reviews, target)
        revisit = sorted((clip for part in plan.values() for clip in part["reviewed"]
                          if clip["id"] not in skip and review_state(clip, reviews[clip["id"]])[0] == "revisit"),
                         key=lambda clip: reviews[clip["id"]]["saved_at"])
        pending = {mission: [clip for clip in part["pending"] if clip["id"] not in skip]
                   for mission, part in plan.items()}
        done = {mission: len(part["reviewed"]) for mission, part in plan.items()}
        size = {mission: len(part["reviewed"]) + len(part["pending"]) for mission, part in plan.items()}
        last = self.clips.get(query.get("last", [""])[0])
        source = last and last["source_identity"]
        order = []
        while len(order) < 4:
            if revisit:
                order.append(revisit.pop(0))
                continue
            same = [(mission, clip) for mission, clips in pending.items() for clip in clips
                    if clip["source_identity"] == source]
            if same:
                # Stay on the same recording so one MP3 decode serves several clips.
                mission, clip = min(same, key=lambda item: item[1]["start_frame"])
            else:
                open_missions = [mission for mission, clips in pending.items() if clips]
                if not open_missions:
                    break
                mission = min(open_missions, key=lambda m: (done[m] / max(1, size[m]), self.missions.index(m)))
                clip = pending[mission][0]
            pending[mission].remove(clip)
            done[mission] += 1
            source = clip["source_identity"]
            order.append(clip)
        return {"items": [{"id": clip["id"], "mp3": self.sources[clip["source_identity"]]["container"] == "mp3"}
                          for clip in order]}

    def clip_detail(self, clip_id):
        clip = self.clips[clip_id]
        feedback = self.reviews().get(clip_id)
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
                  "/recordings.js": ("recordings.js", "text/javascript")}
        try:
            if url.path in assets:
                name, mime = assets[url.path]
                self.reply(f"{mime}; charset=utf-8", (ASSETS / name).read_bytes())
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
            clip = self.server.clips.get(key)
            if clip and resource == "/api/clip":
                self.json_reply(self.server.clip_detail(key))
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
            other = self.server.clips.get(clip_id)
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
        clip = self.server.clips.get(key)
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
    parser.add_argument("--missions", help="Comma-separated missions to verify; defaults to all catalogued missions")
    parser.add_argument("--target", type=int, default=100, help="Clips to verify per mission")
    args = parser.parse_args()
    if args.missions is None:
        if not CATALOG.is_file():
            parser.error("Missing source catalog; prepare the mission inventory or pass --missions.")
        missions = sorted({row["mission"] for row in rows(CATALOG)}, key=int)
    else:
        missions = [m.strip() for m in args.missions.split(",") if m.strip()]
    engine = ROOT.parent / "Apollo_15" / "scripts" / "00_common"
    if not (engine / "audio_sources.py").is_file():
        parser.error(f"The Apollo 15 audio reader is missing at {engine}")
    sys.path.insert(0, str(engine))
    nara = NARA_RESULTS if args.hgx_dir in (current, RUN / "hgx") else args.hgx_dir / "hgx-nara"
    inputs = published_inputs(args.hgx_dir, nara, missions)
    sources, clips = read_clips(inputs)
    prepare_db(args.database)
    with TemporaryDirectory(prefix="apollo-review-audio-", ignore_cleanup_errors=True) as cache_directory:
        cache = Mp3Cache(cache_directory)
        try:
            with ReviewServer(args.port, args.database, sources, clips, cache, missions, args.target) as server:
                stopped = Event()
                watcher = Thread(target=server.watch, args=(args.hgx_dir, nara,
                                 {i[0]: i[-1]["signature"] for i in inputs}, stopped), daemon=True)
                watcher.start()
                print(f"Verification review at http://127.0.0.1:{server.server_port}/ "
                      f"({args.target} clips per mission for Apollo {', '.join(missions)})", flush=True)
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
