"""Spot-check late Apollo 15 IA reel identities against historical text and NARA speech."""
import collections
import concurrent.futures as cf
import argparse
import gzip
import json
from pathlib import Path
import re
import subprocess
import tempfile
import wave
import numpy as np
import torch
from acquire_apollo_audio import A15, OUT, ROOT, read, table, open_url
from faster_whisper import WhisperModel

def words(s):
    return re.findall(r"[a-z0-9']+",s.lower())

def grams(s):
    w=words(s)
    return [tuple(w[i:i+6]) for i in range(len(w)-5)]

def sample(job):
    r,frac=job
    rate,ch,bits,offset = [int(r[k]) for k in ("sample_rate","channels","bits","data_start")]
    sec=int(float(r["available_seconds"])*frac)
    count=rate*ch*(bits//8)
    start=offset+sec*count
    size=45*count
    target=Path(tempfile.gettempdir())/("apollo-audit-"+r["file"]+f"-{sec}.wav")
    if not target.exists():
        with open_url(r["url"],{"Range":f"bytes={start}-{start+size-1}"}) as f:
            if not f.headers.get("Content-Range","").startswith(f"bytes {start}-"):raise ValueError("range")
            b=f.read(size)
            if len(b)!=size:raise ValueError("short read")
        with wave.open(str(target),"wb") as wav:
            wav.setparams((ch,bits//8,rate,0,"NONE","not compressed"));wav.writeframes(b)
    return r,sec,target

def index(rows,textfield,idfields):
    out=collections.defaultdict(set)
    for row in rows:
        ident=tuple(row.get(k,"") for k in idfields)
        for g in grams(row[textfield]):out[g].add(ident)
    return out

def result(recovery=False):
    pdf=index(read(ROOT/"inputs/15/scraped_data/utterance_events.tsv"),"printed_text",["get","event_id"])
    pao=index(read(A15/".local/mission_data/scraped_data/transcript_pao_corrected.tsv"),"text_corrected",["get","event_id"])
    nara=collections.defaultdict(set)
    folder=Path("F:/Apollo_15_data/processing/sg_nara/retimed_transcripts/asr-08ce474a85b7/sources/sg_nara")
    for chunk in folder.glob("*/*/chunks/*/segments.jsonl.gz"):
        reel=chunk.relative_to(folder).parts[0]
        with gzip.open(chunk,"rt",encoding="utf8") as f:
            for line in f:
                row=json.loads(line)
                for g in grams(row["text"]):
                    nara[g].add((reel,round(row["sf"]/44100,1)))
    model=WhisperModel(str(next((Path.home()/".cache/huggingface/hub/models--distil-whisper--distil-large-v3.5-ct2/snapshots").iterdir())),device="cuda",compute_type="float16")
    rows=read(OUT/"apollo15_wav_headers.tsv")
    fractions=(0.15,0.72)
    dest=OUT/"apollo15_audio_spotchecks.tsv"
    if recovery:
        rows=[r for r in rows if r["reel"][:3] in ("599","600","601")]
        fractions=(0.03,0.11,0.25,0.4,0.5,0.61,0.82,0.94)
        dest=OUT/"apollo15_recovery_spotchecks.tsv"
    jobs=[(r,frac) for r in rows for frac in fractions]
    results=[]
    with cf.ThreadPoolExecutor(4) as pool:
        for r,sec,path in pool.map(sample,jobs):
            raw=subprocess.check_output(["ffmpeg","-loglevel","error","-i",str(path),"-ar","16000","-ac","1","-f","f32le","-"])
            segs,_=model.transcribe(np.frombuffer(raw,dtype="<f4"),language="en",beam_size=1,vad_filter=True)
            text=" ".join(s.text.strip() for s in segs)
            hits={}
            for label,d in [("printed",pdf),("pao",pao),("nara",nara)]:
                found=collections.defaultdict(list)
                for g in grams(text):
                    if len(d.get(g,()))==1:
                        found[next(iter(d[g]))].append(" ".join(g))
                hits[label]=[dict(locator=loc,phrase=vals[0],shared_sixgrams=len(set(vals))) for loc,vals in sorted(found.items(),key=lambda kv:-len(kv[1]))[:5]]
            results.append(dict(reel=r["reel"],file=r["file"],file_seconds=sec,seconds_sampled=45,asr=text,**{k:json.dumps(v) for k,v in hits.items()}))
            table(dest,results)
            path.unlink()
            print(r["reel"],sec,len(text),hits["nara"][:1],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery",action="store_true")
    result(parser.parse_args().recovery)
