"""Estimate mission elapsed seconds on continuous, locally validated spans of a tape."""
from bisect import bisect_right
from collections import Counter
from statistics import median


def interpolate(t, knots):
    i = bisect_right(knots, t, key=lambda knot: knot[0])
    if i == 0 or t > knots[-1][0]:
        return None
    x, offset = knots[i-1]
    if t == x:
        return t + offset
    end, following = knots[i]
    return t + offset + (following-offset) * ((t-x)/(end-x))


def clock_get(t, pieces):
    for piece in pieces:
        if piece["usable"] and piece["knots"][0][0] <= t <= piece["knots"][-1][0]:
            return interpolate(t, piece["knots"])
    return None


def errors(values):
    values = sorted(values)
    return {"count": len(values), "within_10s": sum(v <= 10 for v in values),
            "median_s": median(values) if values else None,
            "max_s": max(values, default=None)}


def fit_clock(anchors, legacy_predict):
    # Keep repeated reference lines out of both calibration and evaluation.
    counts = Counter(row for _, _, row in anchors)
    points = [a for a in anchors if counts[a[2]] == 1]
    fit = [a for a in points if a[2] % 8 >= 2]
    validation = [a for a in points if a[2] % 8 == 1]
    test = [a for a in points if a[2] % 8 == 0]
    spans = []
    for t, get, _ in fit:
        offset = get-t
        if spans:
            last, prev = spans[-1][-1]
            gap = t-last
        if not spans or gap <= 0 or gap > 600 or abs(offset-prev) > 6 + .025*gap:
            spans.append([])
        spans[-1].append((t, offset))

    pieces = []
    for span in spans:
        if len(span) < 5 or span[-1][0]-span[0][0] < 60:
            continue
        bins = {}
        for t, off in span:
            bins.setdefault(int((t-span[0][0])/120), []).append((t, off))
        knots = [(median(t for t,_ in b), median(off for _,off in b)) for b in bins.values()]
        if len(knots) < 2:
            continue
        checks = [abs(pred-get) for t,get,_ in validation if (pred := interpolate(t,knots)) is not None]
        pieces.append({"knots": knots, "fit_anchors": len(span), "validation": errors(checks),
                       "usable": len(checks) >= 3 and max(checks) <= 10})

    # The legacy local lookup uses the same fitting anchors for the comparison.
    # Fold zero is untouched by fitting and by the per-span acceptance rule.
    times = [a[0] for a in fit]
    residuals = {k: [] for k in ("legacy", "combined", "curve_only", "curve")}
    for t,get,_ in test:
        old = legacy_predict(t,fit,times)
        curve = clock_get(t,pieces)
        for name, value in (("legacy",old), ("combined",old if old is not None else curve),
                            ("curve",curve), ("curve_only",curve if old is None else None)):
            if value is not None:
                residuals[name].append(abs(value-get))
    return {"units": "knots are [file seconds, GET minus file seconds]", "pieces": pieces,
            "fit_anchors": len(fit), "test_anchors": len(test),
            "test": {k:errors(v) for k,v in residuals.items()}}
