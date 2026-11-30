"""Trial a saved segment's complete wording within each contiguous VAD window."""
import argparse
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import sys
from statistics import median

from review_transcripts import RUN, audio_range, published_inputs, scoring_tokens


def review_trim(result, original):
    """Choose a substantial trim for listening. The full list of raw trials stays available."""
    if original is None:
        return None
    if any(scoring_tokens(result[key] or "") == scoring_tokens(result["text"])
           for key in ("previous_text", "following_text")):
        return None
    candidates = [w for w in result["windows"] if w["proposed_clip_frames"]]
    if not candidates:
        return None
    best = max(candidates, key=lambda w: w["median_word_probability"])
    lo, hi = best["proposed_clip_frames"]
    start, end = original
    rate = result["sample_rate"]
    # All seven listener-approved recuts shortened the clip by at least 3 s.
    # Allow the usual word padding on the opposite edge of a trim.
    if (end - start) - (hi - lo) < 3 * rate or max(start - lo, hi - end) > .2 * rate:
        return None
    return [lo, hi]


def trial(segment_id, timing, source, aligner):
    from audio_sources import Reader, Source
    from mission_align import LABELS, _place, tokens_of
    from mission_asr import resample

    _, chunk, index = segment_id.rsplit("/", 2)
    folder = timing.parent / "chunks" / f"c{int(chunk):05d}"
    receipt = json.loads((folder / "chunk.json").read_bytes())
    data = (folder / "segments.jsonl.gz").read_bytes()
    if receipt["identity_id"] != source["identity_id"] or hashlib.sha256(data).hexdigest() != receipt["segments_sha256"]:
        raise ValueError(f"Timing receipt mismatch: {folder}")
    segments = [json.loads(raw) for raw in gzip.decompress(data).splitlines()]
    i = int(index)
    if not 0 <= i < len(segments):
        raise ValueError(f"Unknown segment: {segment_id}")
    segment = segments[i]
    if not segment["words"] or segment["sf"] is None or segment["ef"] is None:
        raise ValueError(f"No timed words in {segment_id}")
    reader = Reader(Source.from_json(source))
    rate = source["sample_rate"]
    left, right = receipt["cut_frames"]
    if i:
        left = max(left, max((row["ef"] for row in segments[:i] if row["ef"] is not None), default=left))
    if i + 1 < len(segments):
        right = min(right, segments[i + 1]["sf"])
    result = dict(segment=segment_id, text=segment["text"].strip(), source_sha256=source["content_sha256"],
                  sample_rate=rate, original_word_frames=[segment["sf"], segment["ef"]],
                  previous_text=segments[i - 1]["text"].strip() if i else None,
                  following_text=segments[i + 1]["text"].strip() if i + 1 < len(segments) else None,
                  windows=[])
    tokens, owner = tokens_of(segment["words"])
    for start, end, *_ in receipt["windows"]:
        if end <= segment["sf"] or start >= segment["ef"]:
            continue
        a, b = max(start, left), min(end, right)
        if b - a < rate / 10:
            continue
        audio = resample(reader.read(a, b)[0], rate)
        emission = aligner.emissions(audio)
        greedy = emission.argmax(-1).unique_consecutive().tolist()
        entry = dict(tested_frames=[a, b], greedy_ctc="".join(LABELS[n] for n in greedy if n).replace("|", " ").strip(),
                     proposed_clip_frames=None)
        result["windows"].append(entry)
        spans = aligner.path(emission, tokens)
        if spans is None:
            continue
        words = deepcopy(segment["words"])
        _place(dict(pieces=[(0, len(audio), a)], frames16=len(audio), owner=owner), spans, words, rate, len(emission))
        aligned = dict(segment, words=words)
        interval = audio_range(aligned, left, right, source)
        if interval:
            lo, hi = max(a, interval[0]), min(b, interval[1])
            if hi - lo >= 0.35 * rate:
                entry["proposed_clip_frames"] = [lo, hi]
        entry.update(word_frames=[[w["w"].strip(), w["sf"], w["ef"], w["ap"]] for w in words],
                     median_word_probability=median(w["ap"] for w in words))
    result["original_clip_frames"] = audio_range(segment, left, right, source)
    result["suggested_listening_frames"] = review_trim(result, result["original_clip_frames"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segments", nargs="+", help="Published segment ID, e.g. sg15/582-AAA/11/42")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "Apollo_15/scripts/00_common"))
    from mission_align import Aligner, describe
    aligner = Aligner(device=args.device)
    requested = {s.rsplit("/", 2)[0] for s in args.segments}
    missions = {"15" if key.startswith("sg_nara/") else key.split("/")[0][2:] for key in requested}
    inputs = {key: (timing, source) for _, timing, key, source, *_ in
              published_inputs(RUN / "hgx-drift", missions=missions)}
    if requested - inputs.keys():
        parser.error(f"No published timings for {sorted(requested - inputs.keys())}")
    trials = [trial(s, *inputs[s.rsplit("/", 2)[0]], aligner) for s in args.segments]
    print(json.dumps(dict(model=describe(), trials=trials), indent=2))


if __name__ == "__main__":
    main()
