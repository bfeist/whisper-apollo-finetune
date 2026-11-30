"""Screen automatic labels using the original Whisper and CTC word timings."""
import gzip
import hashlib
import json
from statistics import median

from snapshot_sources import INPUTS


def alignment_hold(segment, rate, *, speech_windows=None):
    """Screen for a dominant gap spanning omitted audio, or run the wider timing audit."""
    words = segment["words"]
    if not words or "aligned" not in segment["flags"] or any(w["flags"] for w in words):
        return None
    span = segment["ef"] - segment["sf"]
    for left, right in zip(words, words[1:]):
        gap = right["sf"] - left["ef"]
        if gap <= 3 * rate or 2 * gap <= span:
            continue
        if speech_windows is None:
            return "ctc_gap_dominates_clip"
        # Distinguish a pause inside a retained window from a CTC path crossing
        # audio removed before alignment. Window bounds are native source frames.
        if any(left["ef"] <= previous[1] and following[0] <= right["sf"]
               and following[0] - previous[1] >= rate
               for previous, following in zip(speech_windows, speech_windows[1:])):
            return "ctc_gap_across_speech_windows"
    if speech_windows is not None:
        return None

    # Whisper can collapse a whole utterance at one timestamp. CTC alone can
    # also force text onto noise. Require both weak support and disjoint times.
    start, end = segment.get("wsf"), segment.get("wef")
    if start is None or end is None or len(words) < 3:
        return None
    separation = max(segment["sf"] - end, start - segment["ef"])
    if separation >= rate and all(w.get("ap") is not None for w in words):
        if median(w["ap"] for w in words) < 0.02:
            return "ctc_weak_and_displaced"
    return None


class AlignmentChecks:
    """Read a timing chunk once across legacy, single-word and multiword labels."""

    def __init__(self, published, *, cross_window_only=False):
        self.cross_window_only = cross_window_only
        self.sources = {source["identity_id"]: timing.parent
                        for _, timing, _, source, *_ in published}
        self.chunks = {}

    def reason(self, record):
        identity, rate = record["asr_identity"], record["sample_rate"]
        folder = self.sources.get(identity)
        settings = record.get("asr_settings")
        if folder is None or (settings and folder.parents[3].name != settings):
            # The original Apollo 15 export uses a separately frozen timing run.
            if not settings:
                raise ValueError(f"No timing source for {record['id']}")
            folder = INPUTS / "15/timing" / settings / record["reel"] / identity
        chunk, index = record["segment"].split("/")[-2:]
        path = folder / "chunks" / f"c{int(chunk.removeprefix('c')):05d}"
        if path not in self.chunks:
            receipt = json.loads((path / "chunk.json").read_bytes())
            data = (path / "segments.jsonl.gz").read_bytes()
            if (receipt["identity_id"] != identity or receipt["sample_rate"] != rate or
                    hashlib.sha256(data).hexdigest() != receipt["segments_sha256"]):
                raise ValueError(f"Alignment receipt mismatch: {path}")
            lines = gzip.decompress(data).splitlines()
            holds = {}
            for i, raw in enumerate(lines):
                segment = json.loads(raw)
                reason = alignment_hold(segment, rate, speech_windows=receipt["windows"] if self.cross_window_only else None)
                if reason:
                    holds[i] = reason, segment["sf"], segment["ef"]
            self.chunks[path] = len(lines), holds
        count, holds = self.chunks[path]
        i = int(index)
        if not 0 <= i < count:
            raise ValueError(f"Unknown timing segment: {record['segment']}")
        if i in holds:
            reason, start, end = holds[i]
            if not record["start_frame"] <= start < end <= record["end_frame"]:
                raise ValueError(f"Clip and stored alignment disagree: {record['id']}")
            return reason
        return None
