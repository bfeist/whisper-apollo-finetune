"""Answer-key check of each automatic label type before its labels are trusted for training.

Each label type is measured on randomly sampled clips that a listener verified and marked as a clean
cut. After at least MIN_JUDGED clips, a type passes when the lower end of its 95% interval for exact
wording reaches the target, and fails when the upper end is below it. A type whose rate sits so close
to the target that no result is expected within MAX_JUDGED clips stops early as "close". Passing
types train automatically. For a failing or close type the listener chooses whether to train on it;
until then its labels stay in training.
"""
import json
import math
from pathlib import Path

TARGET = 0.95
TYPES = {
    "reference_match": "Matches the mission transcript",
    "hgx_replace": "HGX replaced one word",
    "hgx_keep": "HGX kept Whisper's word",
    "word_decisions": "HGX decided 2–3 words",
}
CHOICES = ("train", "exclude")
MIN_JUDGED = 20   # No result from fewer judged clips.
MAX_JUDGED = 150  # Listening budget per type before the listener decides from the numbers.


def wilson(successes, total, z=1.96):
    if not total:
        return None
    p = successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return max(0.0, centre - half), min(1.0, centre + half)


def verdict(exact, judged, target=TARGET):
    if judged < MIN_JUDGED:
        return "measuring"
    interval = wilson(exact, judged)
    if interval and interval[0] >= target:
        return "pass"
    if interval and interval[1] < target:
        return "fail"
    return "measuring"


def judged_to_decide(exact, judged, target=TARGET, limit=MAX_JUDGED):
    """Judged clips needed for a result if the current rate holds, or None if not within the limit."""
    rate = exact / judged if judged else 1.0
    return next((n for n in range(max(judged, MIN_JUDGED), limit + 1)
                 if verdict(round(rate * n), n, target) != "measuring"), None)


def state_of(exact, judged, target=TARGET):
    result = verdict(exact, judged, target)
    if result == "measuring" and judged >= MIN_JUDGED and judged_to_decide(exact, judged, target) is None:
        return "close"
    return result


def read_choices(path):
    try:
        data = json.loads(Path(path).read_bytes())
    except FileNotFoundError:
        return {}
    return {k: v for k, v in data.items() if k in TYPES and v in CHOICES}


def write_choice(path, label_type, choice):
    if label_type not in TYPES or choice not in CHOICES + (None,):
        raise ValueError("Choose a label type and train or exclude")
    choices = read_choices(path)
    if choice is None:
        choices.pop(label_type, None)
    else:
        choices[label_type] = choice
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(choices, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)
    return choices


def summary(counts, choices, target=TARGET):
    """counts: {type: {"exact": n, "judged": n, ...}}. Returns one row per label type in display order."""
    rows = []
    for key, name in TYPES.items():
        c = counts.get(key, {})
        exact, judged = c.get("exact", 0), c.get("judged", 0)
        state = state_of(exact, judged, target)
        choice = choices.get(key)
        # Below MIN_JUDGED a near-target rate has no projection yet; ask for the minimum first.
        needed = (judged_to_decide(exact, judged, target) or MIN_JUDGED) if state == "measuring" else None
        # Audio-flagged listens are not judged, so convert judged clips still needed into listens.
        judged_share = judged / c["listened"] if c.get("listened") else 1.0
        rows.append(dict(c, type=key, name=name, exact=exact, judged=judged, state=state,
                         interval=wilson(exact, judged), choice=choice,
                         judged_needed=needed - judged if needed else None,
                         listens_needed=math.ceil((needed - judged) / max(judged_share, 0.5)) if needed else None,
                         trains=state == "pass" or choice != "exclude",
                         needs_choice=state in ("fail", "close") and choice is None))
    return rows


def excluded_types(counts, choices, target=TARGET):
    return {row["type"] for row in summary(counts, choices, target) if not row["trains"]}
