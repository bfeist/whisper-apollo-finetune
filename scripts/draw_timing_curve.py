"""Draw Figure 4 from the saved Apollo 11 reel 173-AAA timing and reference receipts."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator


REEL = "173-AAA"
IDENTITY = "625ea3f0e6dbacc4"
EXAMPLE_LINE = 8408
CLOCK_SHA = "675837e4991a9ea81c64085c73ca2bbc38deb55a4df5eb82ab88aa4d02fa213d"


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Evidence checksum mismatch for {path.name}")
    return data


def timestamp(seconds, decimals=0):
    scale = 10 ** decimals
    whole, fraction = divmod(round(seconds * scale), scale)
    hours, rest = divmod(whole, 3600)
    minutes, secs = divmod(rest, 60)
    stamp = f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return stamp + (f".{fraction:0{decimals}d}" if decimals else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="Project directory containing inputs and runs")
    parser.add_argument("--output", type=Path, default=Path("docs/figures/figure04_timing_curve"))
    args = parser.parse_args()
    root = args.evidence.resolve()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sg_hgx import anchor_points, finished_source, load_references, predict, tokens
    from tape_clock import clock_get, fit_clock

    base = root / "runs/sg"
    key = f"sg11/{REEL}"
    with (root / "inputs/sg_runs/sources.tsv").open(encoding="utf-8-sig") as handle:
        catalog, = (r for r in csv.DictReader(handle, delimiter="\t") if r["key"] == key)
    assert (catalog["mission"], catalog["reel"], catalog["feed"]) == ("11", REEL, "commentary_with_sg")
    source_file, = (base / "timings").glob(f"*/sources/{key}/{IDENTITY}/source.json")
    source, receipts = finished_source(source_file.parent)
    folder = base / "hgx-drift/11" / REEL / IDENTITY
    report = json.loads((folder / "report.json").read_bytes())
    assert report["clock_sha256"] == CLOCK_SHA
    clock = json.loads(checked(folder / "clock.json", CLOCK_SHA))
    assert source["key"] == clock["source"] == report["source"] == key
    assert source["identity_id"] == clock["identity"] == report["identity"] == IDENTITY
    assert source["content_sha256"] == clock["source_sha256"] == report["source_sha256"]
    rate = source["sample_rate"]
    segments = []
    for path, receipt in receipts:
        buf = checked(path.with_name("segments.jsonl.gz"), receipt["segments_sha256"])
        segments.extend(json.loads(line) for line in gzip.decompress(buf).splitlines())
    assert len(receipts) == report["chunks"] and len(segments) == report["segments"]
    segments.sort(key=lambda s: (s["sf"], s["ef"]))
    (events, _, grams, reference_sha), _ = load_references("11")
    assert reference_sha == clock["reference_sha256"] == report["reference_sha256"]
    raw = anchor_points(segments, rate, grams)
    rebuilt = json.loads(json.dumps(fit_clock(raw, predict)))
    assert all(clock[k] == v for k, v in rebuilt.items())
    frequency = Counter(line for _, _, line in raw)
    points = [p for p in raw if frequency[p[2]] == 1]
    fit = [p for p in points if p[2] % 8 >= 2]
    validation = [p for p in points if p[2] % 8 == 1]
    test = [p for p in points if p[2] % 8 == 0]
    times = [p[0] for p in fit]
    tape, get, line = next(p for p in test if p[2] == EXAMPLE_LINE)
    segment, = (s for s in segments if s["sf"] / rate == tape)
    words = tokens(segment["text"])
    reference, = (e for e in events if e[1] == line)
    phrases = {tuple(words[i:i+6]) for i in range(min(4, len(words)-5))}
    assert any(grams.get(p) == (get, line) and any(tuple(reference[4][i:i+6]) == p
               for i in range(len(reference[4])-5)) for p in phrases)
    estimate = clock_get(tape, clock["pieces"])
    assert estimate is not None and predict(tape, fit, times) is None

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                         "svg.fonttype": "none", "svg.hashsalt": "apollo11-173-figure4",
                         "axes.spines.top": False, "axes.spines.right": False})
    ink, muted, teal, blue, grid = "#172f43", "#435970", "#137367", "#336ba0", "#d9dfe2"
    fig = plt.figure(figsize=(10.3, 8.5), facecolor="white")
    fig.text(.055,.965,"Mapping Apollo 11 reel 173-AAA to mission time", va="top", fontsize=22, weight="bold", color=ink)
    fig.text(.055,.906,"A six-word match near the start of a Whisper segment identifies one historical transcript line.", color=muted)
    fig.text(.055,.856,f"Whisper on tape   {timestamp(tape, 2)}", color=ink, fontsize=15, weight="bold")
    fig.text(.515,.856,f"Historical transcript   GET {timestamp(get)}", color=ink, fontsize=15, weight="bold")
    fig.text(.055,.815,f"Same words, two timestamps. Line {line:,} was held out to test the clock.", color=muted)
    ax = fig.add_axes([.118,.435,.848,.324])
    bx = fig.add_axes([.118,.152,.848,.146], sharex=ax)
    duration = source["frames"] / rate / 60
    for a in (ax,bx):
        a.grid(color=grid, lw=.7)
        a.set_axisbelow(True)
        a.set_xlim(0,duration)
        a.spines["left"].set_color(grid)
        a.spines["bottom"].set_color(grid)
        a.tick_params(colors=muted)
        a.xaxis.set_major_locator(MultipleLocator(30))
    ax.tick_params(labelbottom=False)
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda h,_: f"{h:.0f}:00"))
    ax.set_ylabel("Mission time (GET, h:mm)", color=ink)
    ax.set_title("Transcript matches and the validated clock", loc="left", color=ink, weight="bold", pad=9)
    for piece in clock["pieces"]:
        if not piece["usable"]:
            continue
        knots = piece["knots"]
        ax.plot([t/60 for t,_ in knots],[(t+d)/3600 for t,d in knots], color=teal,lw=3.6,zorder=2)
        bx.axvspan(knots[0][0]/60,knots[-1][0]/60,color=teal,alpha=.07,lw=0)
    for group,marker,color in [(fit,"o","#8999a4"), (validation,"x","#996025"), (test,"o",blue)]:
        ax.scatter([t/60 for t,g,l in group],[g/3600 for t,g,l in group], s=17, marker=marker,
                   c=color,linewidths=.85,zorder=3)
    ax.scatter(tape/60,get/3600,s=165,facecolors="none",edgecolors=ink,lw=1.8,zorder=4)
    ax.annotate("Held-out example", (tape/60,get/3600),xytext=(7,33),textcoords="offset points",
                arrowprops={"arrowstyle":"-", "color":ink}, color=ink,fontsize=11)
    handles=[Line2D([],[],ls="none",marker=m,color=c,label=f"{name} ({len(group)})",ms=5)
             for group,m,c,name in [(fit,"o","#8999a4","Fit"),(validation,"x","#996025","Validation"),(test,"o",blue,"Held out")]]
    handles.append(Line2D([],[],color=teal,lw=3,label="Validated curve"))
    ax.legend(handles=handles, loc="upper left", fontsize=10, ncol=2, framealpha=.95)
    fig.text(.118,.391,"Each dot pairs a tape time with a transcript time. The curve interpolates local median offsets", color=muted, fontsize=11)
    fig.text(.118,.362,"between those clocks and stops where the matches no longer support it.", color=muted, fontsize=11)
    bx.set_title("Clock error at held-out matches inside the validated span",loc="left",color=ink,weight="bold",pad=8)
    bx.axhline(0,color=muted,lw=.8)
    for t,g,_ in test:
        v = clock_get(t,clock["pieces"])
        if v is not None:
            bx.scatter(t/60,v-g,s=32,color=blue,zorder=3)
    bx.scatter(tape/60,estimate-get,s=145,facecolors="none",edgecolors=ink,lw=1.6,zorder=4)
    bx.set_ylabel("Error (seconds)",color=ink)
    bx.set_xlabel("Elapsed time in this recording (minutes)",color=ink)
    bx.set_ylim(-8.5,4.5)
    bx.set_yticks([-8,-4,0,4])
    scores=clock["test"]
    fig.text(.055,.064,f'Nearby anchors cover {scores["legacy"]["count"]} of {len(test)} held-out matches. Adding the curve covers {scores["combined"]["count"]} of {len(test)}.',color=ink,weight="bold")
    fig.text(.055,.027,"Error is predicted GET minus the historical transcript timestamp.",color=muted,fontsize=11)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output.with_suffix(".png"),dpi=180)
    fig.savefig(args.output.with_suffix(".svg"),metadata={"Date":None})
    svg = args.output.with_suffix(".svg")
    svg.write_bytes(b"\n".join(line.rstrip() for line in svg.read_bytes().splitlines()) + b"\n")
    plt.close(fig)
    print(f"{len(points)} matches: {len(fit)} fit, {len(validation)} validation, {len(test)} held out")
    print(f"Line {line}: tape {timestamp(tape,2)}, GET {timestamp(get)}, curve {timestamp(estimate,2)}, error {estimate-get:+.4f} s")
    print(json.dumps(scores,indent=2))


if __name__ == "__main__":
    main()
