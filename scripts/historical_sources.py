"""Match complete training labels to timed, source-linked journal and PDF passages."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from difflib import SequenceMatcher
from functools import lru_cache

from build_dataset import WORD, tokens
from snapshot_sources import INPUTS, rows


def covered_missions(missions):
    covered = set()
    for mission in missions:
        path = INPUTS / str(mission) / "historical_readings.tsv"
        if not path.exists():
            raise FileNotFoundError(f"Run prepare_flight_references.py for Apollo {mission}")
        with path.open(encoding="utf-8") as f:
            next(f, None)  # header
            if next(f, None):
                covered.add(mission)
    return covered


class HistoricalReadings:
    def __init__(self, readings):
        self.by_id = {}
        self.following = {}
        self.previous = {}
        self.lines = {}
        for line, row in enumerate(readings, 2):
            if row["edition"] not in {"afj", "alsj", "printed"} or not row["url"] or not row["chapter_sha256"]:
                raise ValueError("Historical reading lacks edition or source receipt")
            if row["event_id"] in self.by_id:
                raise ValueError(f"Duplicate source passage {row['event_id']}")
            key = row["event_id"]
            self.by_id[key] = row
            self.lines[key] = line
            prior = self.by_id.get(row.get("previous_event"))
            if (prior and prior["chapter_sha256"] == row["chapter_sha256"] and prior["edition"] == row["edition"]
                    and 0 <= int(row["get_seconds"]) - int(prior["get_seconds"]) <= 30):
                self.following[prior["event_id"]] = row
                self.previous[key] = prior
        self.ordered = sorted(readings, key=lambda r: int(r["get_seconds"]))
        self.times = [int(r["get_seconds"]) for r in self.ordered]

    def context(self, ref):
        first, last = ref["parts"][0], ref["parts"][-1]
        before = self.previous.get(first["event_id"])
        after = self.following.get(last["event_id"])
        return {"previous": before["text"] if before else "",
                "matched_rows": [self.by_id[p["event_id"]]["text"] for p in ref["parts"]],
                "following": after["text"] if after else ""}

    def _matches(self, row, words, substitutions):
        """Start anywhere in this row and follow consecutive speech in document order."""
        n = len(words)
        sequence = list(tokens(row["text"]))
        starts = len(sequence)
        sections = [(row, 0, starts)]
        end_get = int(row["get_seconds"]) + 30
        tail = row
        while len(sequence) < starts + n - 1:
            tail = self.following.get(tail["event_id"])
            if not tail or int(tail["get_seconds"]) > end_get:
                break
            offset = len(sequence)
            sequence.extend(tokens(tail["text"]))
            sections.append((tail, offset, len(sequence)))
        for i in range(min(starts, len(sequence)-n+1)):
            window = sequence[i:i+n]
            if window == words:
                cost = 0
            elif (substitutions and n >= 5 and (window[:2] == words[:2] or window[-2:] == words[-2:])
                  and sum(a != b for a,b in zip(words, window)) == 1):
                cost = 1
            else:
                continue
            parts = []
            for source, begin, end in sections:
                left, right = max(i, begin)-begin, min(i+n, end)-begin
                if left < right:
                    parts.append(self.part(source, left, right))
            yield cost, self.reference(row, parts)

    @staticmethod
    def part(row, start, end):
        offsets = list(WORD.finditer(row["text"]))
        excerpt = row["text"][offsets[start].start():offsets[end-1].end()]
        return dict(event_id=row["event_id"], get_seconds=int(row["get_seconds"]), source_url=row["url"],
                    start_token=start, end_token=end, text=excerpt)

    @staticmethod
    def reference(row, parts):
        return dict(edition=row["edition"], event_id=row["event_id"], get_seconds=int(row["get_seconds"]),
                    source_url=row["url"], source_sha256=row["chapter_sha256"],
                    text=" ".join(p["text"] for p in parts), parts=parts)

    def locate(self, words, low, high, *, substitutions=False, preferred=None, stamp=None):
        if not words:
            return None
        lo, hi = bisect_left(self.times, low), bisect_right(self.times, high)
        matches = [(cost, ref) for row in self.ordered[lo:hi]
                   for cost, ref in self._matches(row, words, substitutions)]
        if not matches:
            return None
        best = min(c for c, _ in matches)
        refs = [r for c,r in matches if c == best]
        exact_time = [r for r in refs if r["get_seconds"] == stamp]
        refs = exact_time or refs
        cited = [r for r in refs if r["edition"] == preferred]
        refs = cited or refs
        # Coalesce parallel editions of the same call, never two positions within a document.
        if (len({r["source_sha256"] for r in refs}) == len(refs)
                and len({(r["get_seconds"], tuple(tokens(r["text"]))) for r in refs}) == 1):
            return refs[0]

    def support(self, event, get, label, edition=None, *, linked=False):
        """Rebind an already matched clip to the historical exchange, independently of its HGX label."""
        words = tokens(label)
        if not words or get is None:
            return None
        direct = self.by_id.get(event)
        if direct and int(direct["get_seconds"]) == get:
            matches = list(self._matches(direct, words, substitutions=linked))
            if matches:
                cost = min(c for c, _ in matches)
                best = [ref for c, ref in matches if c == cost]
                return best[0] if len(best) == 1 else None
            if linked:
                # A published match to this historical event already establishes coverage.
                return self.reference(direct, [self.part(direct, 0, len(tokens(direct["text"])))])
            return None
        radius = 2 if len(words) >= 6 else 0
        ref = self.locate(words, get-radius, get+radius, preferred=edition, stamp=get, substitutions=linked)
        if ref or not linked or len(words) < 6:
            return ref
        # Legacy mission masters can differ from the archived edition. Bridge the
        # published match using a distinctive phrase on the same transcript clock.
        lo, hi = bisect_left(self.times, get-radius), bisect_right(self.times, get+radius)
        anchors = set()
        for row in self.ordered[lo:hi]:
            block = SequenceMatcher(None, words, tokens(row["text"]), autojunk=False).find_longest_match()
            if block.size >= 6:
                anchors.add(tuple(words[block.a:block.a+block.size]))
        if anchors:
            longest = [a for a in anchors if len(a) == max(map(len, anchors))]
            if len(longest) == 1:
                return self.locate(list(longest[0]), get-radius, get+radius, preferred=edition, stamp=get)

    def verify(self, ref):
        """Replay source locations, including row order, without comparing the words with the label."""
        parts = ref["parts"]
        first = self.by_id[ref["event_id"]]
        row = first
        rebuilt = []
        for index, part in enumerate(parts):
            if index:
                row = self.following.get(row["event_id"])
            if not row or row["event_id"] != part["event_id"]:
                return False
            start, end = part["start_token"], part["end_token"]
            size = len(tokens(row["text"]))
            if (not 0 <= start < end <= size or (index and start != 0)
                    or (index < len(parts)-1 and end != size)):
                return False
            rebuilt.append(self.part(row, start, end))
        return bool(parts) and self.reference(first, rebuilt) == ref


class PassageUsage:
    """Allow disjoint excerpts of a turn within a split and reject repeated words across tapes."""
    def __init__(self):
        self.turns = {}
        self.positions = defaultdict(list)

    def claim(self, mission, event, split, ref):
        binding = (ref["source_sha256"], split)
        if self.turns.get((mission, event), binding) != binding:
            return False
        spans = []
        for part in ref["parts"]:
            key = (mission, part["event_id"])
            start, end = part["start_token"], part["end_token"]
            if any(s != split or (a < end and start < b) for a,b,s in self.positions[key]):
                return False
            spans.append((key, (start, end, split)))
        self.turns[mission, event] = binding
        for key, span in spans:
            self.positions[key].append(span)
        return True


@lru_cache(maxsize=None)
def mission_readings(mission):
    path = INPUTS / str(mission) / "historical_readings.tsv"
    if not path.is_file():
        raise FileNotFoundError(f"Prepare the historical readings first: {path}")
    return HistoricalReadings(rows(path))
