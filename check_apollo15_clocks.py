"""Compare the fitted Apollo 15 Internet Archive reel clocks with the Apollo 15 project's drift maps.

Both clocks map file seconds to GET, but they come from separate fits: sg_hgx.py fits piecewise
knots to unique transcript phrases, while the drift maps fit a polynomial rate and per-segment
constants to the anchors in inputs/15/sg/sg_anchors.tsv. Agreement checks the new pipeline's timing.
Disagreement points to a splice, a misplaced anchor or a reel identity problem worth listening to.
"""
import argparse
import json
from statistics import median

from snapshot_sources import ROOT, atomic_write
from tape_clock import clock_get

DRIFT = ROOT / "inputs/15/sg/sg_drift_maps.json"
HGX = ROOT / "runs/sg/hgx-drift/15"
OUT = HGX / "clock_comparison.json"


def drift_get(t, reel):
    """GET from the Apollo 15 drift map, only inside a segment's anchored range."""
    for seg in reel["segments"]:
        if (seg["constant_s"] is not None and seg["first_anchor_s"] is not None
                and seg["first_anchor_s"] <= t <= seg["last_anchor_s"]):
            ratio = t / reel["drift_scale_s"]
            drift = sum(c * ratio ** d for d, c in enumerate(reel["drift_coefficients_s"], start=1))
            return t + drift + seg["constant_s"]
    return None


def compare(step):
    maps = {r["sha256"]: r for r in json.loads(DRIFT.read_bytes())["reels"] if r["status"] == "fitted"}
    reels = {}
    for path in sorted(HGX.glob("*/*/clock.json")):
        clock = json.loads(path.read_bytes())
        reel = path.parts[-3]
        drift = maps.get(clock["source_sha256"])
        entry = {"usable_pieces": sum(p["usable"] for p in clock["pieces"]), "drift_map": drift is not None}
        if drift:
            diffs = []
            for piece in clock["pieces"]:
                if not piece["usable"]:
                    continue
                t, end = piece["knots"][0][0], piece["knots"][-1][0]
                while t <= end:
                    if (ours := clock_get(t, clock["pieces"])) is not None and (theirs := drift_get(t, drift)) is not None:
                        diffs.append(abs(ours - theirs))
                    t += step
            diffs.sort()
            entry.update(compared_points=len(diffs), median_s=median(diffs) if diffs else None,
                         p95_s=diffs[int(0.95 * (len(diffs) - 1))] if diffs else None,
                         max_s=diffs[-1] if diffs else None,
                         within_10s=sum(d <= 10 for d in diffs))
        reels[reel] = entry
    compared = [r for r in reels.values() if r.get("compared_points")]
    points = sum(r["compared_points"] for r in compared)
    result = {"step_s": step, "reels": len(reels), "reels_compared": len(compared),
              "points": points, "within_10s": sum(r["within_10s"] for r in compared),
              "reels_over_10s": sorted(k for k, r in reels.items() if r.get("max_s") is not None and r["max_s"] > 10),
              "by_reel": reels}
    atomic_write(OUT, json.dumps(result, indent=2).encode())
    print(json.dumps({k: v for k, v in result.items() if k != "by_reel"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=float, default=30.0, help="Seconds between compared file times")
    compare(parser.parse_args().step)
