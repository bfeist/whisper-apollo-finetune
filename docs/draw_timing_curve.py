"""Reproduce the illustrated Apollo 13 clock example from local run receipts."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter


def hms(t):
    s = int(t)
    return f"{s//3600:02d}:{s//60%60:02d}:{s%60:02d}"


def main():
    argp = argparse.ArgumentParser(description=__doc__)
    argp.add_argument("evidence", type=Path, help="Project directory containing inputs/ and runs/")
    argp.add_argument("--output", type=Path, default=Path("docs/figures/figure04_timing_curve"))
    args = argp.parse_args()
    root = args.evidence.resolve()
    sys.path.insert(0, str(root))
    from sg_hgx import anchor_points, finished_source, load_references, predict, tokens
    from tape_clock import clock_get, fit_clock

    reel = "426-AAA-tr3"
    identity = "1545e42ff2c2f0e4"
    source_dir = next((root / "runs/sg/timings").glob(f"*/sources/sg13/{reel}/{identity}/source.json")).parent
    source, receipts = finished_source(source_dir)
    sample_rate = source["sample_rate"]
    segments = []
    for path, receipt in receipts:
        buf = path.with_name("segments.jsonl.gz").read_bytes()
        assert hashlib.sha256(buf).hexdigest() == receipt["segments_sha256"]
        segments.extend(json.loads(line) for line in gzip.decompress(buf).splitlines())
    segments.sort(key=lambda s: (s["sf"], s["ef"]))
    (events, _, grams, ref_sha), _ = load_references("13")
    saved = json.loads((root / f"runs/sg/hgx-drift/13/{reel}/{identity}/clock.json").read_bytes())
    points = anchor_points(segments, sample_rate, grams)
    reproduced = json.loads(json.dumps(fit_clock(points, predict)))
    assert ref_sha == saved["reference_sha256"] and all(saved[k] == v for k,v in reproduced.items())
    duration = receipts[-1][1]["nominal_frames"][1] / sample_rate
    counts = Counter(line for _, _, line in points)
    points = [(t, g, line) for t,g,line in points if counts[line] == 1]
    fit = [(t,g,l) for t,g,l in points if l % 8 >= 2]
    val = [(t,g,l) for t,g,l in points if l % 8 == 1]
    test = [(t,g,l) for t,g,l in points if l % 8 == 0]
    times = [a[0] for a in fit]
    tex, gex, lex = next(p for p in test if p[2] == 10480)
    chosen = next(s for s in segments if s["sf"]/sample_rate == tex)
    words = tokens(chosen["text"])
    phrase = next(gram for i in range(min(4,len(words)-5))
                  if grams.get(gram := tuple(words[i:i+6])) == (gex,lex))
    ref = next(e for e in events if e[1] == lex)
    assert any(tuple(ref[4][i:i+6]) == phrase for i in range(len(ref[4])-5))
    example = clock_get(tex,saved["pieces"])
    assert example is not None

    dark, grey, teal, blue, ochre = "#172b43", "#465c73", "#007e7e", "#3d6fad", "#9d5b16"
    muted, grid = "#9cadbc", "#dbe3eb"
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":12, "text.color":dark,
                         "axes.labelcolor":dark, "xtick.color":grey, "ytick.color":grey,
                         "axes.spines.top":False, "axes.spines.right":False, "svg.fonttype":"none"})
    fig = plt.figure(figsize=(12,10), facecolor="#ffffff")
    ax = fig.add_axes((.10,.375,.85,.296))
    bx = fig.add_axes((.10,.13,.85,.14), sharex=ax)
    fig.text(.055,.965,"How a transcript puts a tape on mission time",fontsize=25,weight="bold",va="top")
    fig.text(.055,.920,"APOLLO 13  /  REEL 426-AAA, TRACK 3  /  6 H 31 MIN OF RECORDING",
             fontsize=11,weight="bold",color=teal,va="top")
    fig.text(.055,.874,"1   Match a distinctive six-word phrase",fontsize=14,weight="bold")
    fig.text(.055,.830,f'Whisper  {hms(tex)}.{round((tex%1)*100):02d} into file     +     Historical transcript  GET {hms(gex)}',
             fontsize=13)
    fig.text(.055,.790,f'The same phrase:  “{" ".join(phrase)}”    →    one anchor linking the two clocks',
             fontsize=13,color=grey)
    fig.text(.055,.728,"2   Follow the offset, not the absolute clock",fontsize=14,weight="bold")
    fig.text(.055,.698,"A flat line would mean a fixed offset. A changing offset may reflect drift, discontinuities, or transcript timing noise.",
             fontsize=11,color=grey)
    zero=448400.0
    ylo,yhi=-14,11
    offscale=sum(not ylo <= g-t-zero <= yhi for t,g,_ in points)
    for a in (ax,bx):
        a.set_axisbelow(True)
        a.grid(axis="both",color=grid,linewidth=.7)
        a.spines["left"].set_color(grid)
        a.spines["bottom"].set_color(grid)
        a.set_xlim(0,duration)
        for p in saved["pieces"]:
            ks = p["knots"]
            if p["usable"]:
                a.axvspan(ks[0][0],ks[-1][0],color=teal,alpha=.08,lw=0)
    for pts,c,marker in ((fit,muted,"o"),(val,ochre,"x"),(test,blue,".")):
        ax.scatter([t for t,_,_ in pts],[g-t-zero for t,g,_ in pts],color=c,marker=marker,s=15,
                   alpha=.85,linewidths=.8,zorder=3)
    for p in saved["pieces"]:
        x,y=zip(*p["knots"])
        ax.plot(x,[z-zero for z in y],color=teal if p["usable"] else grey,
                lw=2.1 if p["usable"] else 1.35,ls="-" if p["usable"] else "--",
                marker="." if p["usable"] else None,zorder=4)
    ax.scatter([tex],[gex-tex-zero],s=155,facecolor="none",edgecolor=dark,lw=1.4,zorder=6)
    ax.annotate("Example above",xy=(tex,gex-tex-zero),xytext=(tex+350,6.6),
                arrowprops={"arrowstyle":"-","color":dark},fontsize=10,color=dark)
    ax.set_ylim(ylo,yhi)
    ax.set_ylabel("GET minus tape time\nrelative to 124:33:20 (s)",labelpad=9)
    ax.tick_params(axis="x",labelbottom=False)
    handles=[Line2D([],[],marker="o",color=muted,linestyle="None",label="Fit anchor"),
             Line2D([],[],marker="x",color=ochre,linestyle="None",label="Validation anchor"),
             Line2D([],[],marker=".",color=blue,linestyle="None",label="Held-out anchor"),
             Line2D([],[],color=teal,lw=2,label="Accepted curve"),
             Line2D([],[],color=grey,ls="--",label="Rejected fit")]
    ax.legend(handles=handles,loc="lower right",ncol=3,fontsize=9,framealpha=.92)
    fig.text(.102,.350,f"{offscale} phrase matches lie outside the plotted vertical range. Blank and rejected spans have no curve prediction.",
             fontsize=10,color=grey)
    fig.text(.055,.310,"3   Test the accepted spans on unseen anchors",fontsize=14,weight="bold")
    extra=0
    for t,g,l in test:
        v=clock_get(t,saved["pieces"])
        if v is None: continue
        fallback=predict(t,fit,times) is None
        extra += fallback
        bx.scatter(t,v-g,c=teal if fallback else blue,marker="D" if fallback else "o",
                   s=35 if fallback else 21,zorder=3)
    assert extra == saved["test"]["curve_only"]["count"] == 6
    bx.axhline(0,color=grey,lw=.8)
    bx.set_ylim(-6.5,6.5)
    bx.set_yticks([-6,0,6])
    bx.set_ylabel("Predicted − recorded\ntranscript GET (s)",labelpad=9)
    bx.xaxis.set_major_locator(plt.MultipleLocator(3600))
    bx.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{int(x/3600)}:00"))
    bx.set_xlabel("Elapsed time within the recording (hours:minutes)",labelpad=7)
    bx.legend(handles=[Line2D([],[],marker="o",color=blue,linestyle="None",label="Held out; curve predicts"),
                       Line2D([],[],marker="D",color=teal,linestyle="None",label="Curve fills a local-lookup miss")],
              loc="lower right",fontsize=9,framealpha=.95)
    fig.text(.055,.044,"58 held-out anchors  •  Nearby-anchor lookup: 51  •  Lookup + curve fallback: 57  •  All 6 added within 1.26 s",
             fontsize=11,weight="bold",color=dark)
    fig.text(.055,.019,"Errors are against historical transcript times, not against independent timecode or hand-aligned audio.",
             fontsize=10,color=grey)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output.with_suffix(".png"),dpi=180)
    fig.savefig(args.output.with_suffix(".svg"),metadata={"Date":None})
    print(f"{len(points)} unique anchors; {offscale} off-axis; {len(fit)} fit / {len(val)} validation / {len(test)} held out; example error={example-gex:.3f}s")


if __name__=="__main__":
    main()
