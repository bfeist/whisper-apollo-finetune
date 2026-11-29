"""Compare JSC rows, individual archive objects, local copies and NARA catalog candidates."""
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from functools import lru_cache
import struct
from acquire_apollo_audio import *
from inventory_common import ia_file_key


@lru_cache(maxsize=None)
def wave_info(path):
    size=path.stat().st_size
    if not size: return "empty",0,0
    if path.suffix.lower()!=".wav": return "compressed",0,0
    with path.open("rb") as f:
        header=f.read(12)
        if header[:4] not in (b"RIFF",b"RF64",b"BW64") or header[8:]!=b"WAVE":
            return "unrecognized WAV header",0,0
        rate=0
        data64=0
        for _ in range(200):
            h=f.read(8)
            if len(h)!=8:break
            tag,length=struct.unpack("<4sI",h)
            start=f.tell()
            if tag==b"fmt " and length>=16:
                _,_,_,rate,_,_=struct.unpack("<HHIIHH",f.read(16))
            if tag==b"ds64" and length>=24:
                _,data64,_=struct.unpack("<QQQ",f.read(24))
            if tag==b"data" and rate:
                if length==0xffffffff and data64: length=data64
                if length in (0,0xffffffff):
                    return "unspecified WAV data size",0,round((size-start)/rate,3)
                have=min(size-start,length)
                return ("WAV payload present" if have==length else "truncated WAV payload",
                        round(length/rate,3),round(have/rate,3))
            if start+length>size:break
            f.seek(start+length+(length%2))
    return "WAV data chunk unresolved",0,0


def hms(x):
    m=re.fullmatch(r"(\d{1,3}):(\d\d)(?::(\d\d))?",x.strip())
    if m and int(m[2])<60 and int(m[3] or 0)<60:return int(m[1])*3600+int(m[2])*60+int(m[3] or 0)


def nara_get(x):
    m=re.fullmatch(r"(\d{3}):(\d{2}):(\d{2}):(\d{2})",x)
    if not m:return None
    d,h,mm,s=map(int,m.groups())
    if d>20 or h>23 or mm>59 or s>59:return None
    return ((24*d+h)*60+mm)*60+s


def report():
    jobs=read(OUT/"audio_sources.tsv")
    receipts={r["url"]:r for r in map(json.loads,(OUT/"audio_receipts.jsonl").open(encoding="utf8"))}
    paths=defaultdict(list)
    alternate=defaultdict(list)
    # Retain project originals plus the specifically selected legacy feeds elsewhere in the audio tree.
    for n in MISSIONS:
        audio=SHARE/f"Apollo {n}"/"Audio"
        for folder in ("Internet Archive","NARA"):
            for p in (audio/folder).rglob("*"):
                if p.suffix.lower() in AUDIO:paths[n,p.name.lower()].append(p)
    selected=read(ROOT/"inputs/sg_runs/sources.tsv")
    for r in selected:
        n=int(r["mission"]);p=SHARE/f"Apollo {n}"/"Audio"/r["relative_path"]
        if p.is_file() and p.stat().st_size:alternate[n,r["reel"]].append(p)
    jsc_missions = defaultdict(set)
    for r in read(OUT/"jsc_tapes.tsv"):
        if r["key"]: jsc_missions[r["key"]].add(r["mission"])
    a17 = {r["reel"]:r for r in read(OUT/"apollo17_mp3_coverage.tsv")}
    offline_objects={r["url"] for r in read(OUT/"nara_object_checks.tsv") if r["payload"]=="HTML"}
    checked_path=OUT/"existing_ia_checksums.jsonl"
    checked={r["url"]:r for r in map(json.loads,checked_path.open(encoding="utf8"))} if checked_path.exists() else {}
    def audit(j):
        n=int(j["mission"]); r=receipts.get(j["url"],{})
        path=Path(r["path"]) if r.get("path") else None
        status=r.get("status","pending")
        if n==17 and j["archive"]=="IA" and j["key"] in a17 and j["file"].lower().endswith(".wav"):
            versions=alternate[n,j["key"]]
            if versions:
                path=versions[-1]
                status="held as MP3"
                r=dict(r,detail=" | ".join(str(p) for p in versions),digest="")
        if not path:
            name=j["file"].lower()
            valid=[p for p in paths[n,name] if p.stat().st_size==int(j["size"])>0]
            if valid:
                path=valid[0]
                if status=="pending":status="held by name and size"
            elif status=="same archive digest":
                primary=receipts.get(r["detail"],{})
                if primary.get("path"):path=Path(primary["path"])
            elif j["size"]=="0":status="empty archive object"
        check=checked.get(j["url"])
        if check and check["status"]=="verified" and path and str(path).casefold()==check["path"].casefold():
            status="held and verified"
            r=dict(r,digest=check["local_md5"])
        if check and check["status"]=="recovered":
            path=Path(check["recovered_path"])
            if path==Path(check["path"]):
                status="repaired in place"
                detail="Replaced checksum-mismatched file at its original path"
            else:
                status="downloaded"
                detail="Verified repair staged for replacement of "+check["path"]
            r=dict(r,digest=check["expected_md5"],detail=detail)
        if j["url"] in offline_objects:
            status="catalog only"
            path=None
            r=dict(r,size=j["size"],digest="",detail="Live record has no digital objects. Old URL returned HTML.")
        v,declared,usable=wave_info(path) if path and path.is_file() else ("",0,0)
        if status=="held as MP3" and n==17 and j["key"] in a17:
            m=a17[j["key"]]
            declared=float(m["ia_declared_seconds"])
            usable=max(float(x) for x in m["held_mp3_seconds"].split(" | "))
            if float(m["ia_mp3_seconds"])+10<declared and usable+10<declared:
                v="truncated published and local MP3"
        other = sorted(jsc_missions.get(j["key"],set()) - {f"Apollo {n}"}) if j["archive"]=="IA" else []
        return dict(j,other_jsc_mission=" | ".join(other),expected_bytes=r.get("size",j["size"]),status=status,path=str(path) if path else "",local_bytes=path.stat().st_size if path and path.exists() else 0,
                    payload=v,header_seconds=declared,available_seconds=usable,digest=r.get("digest",""),details=r.get("detail",""))
    with ThreadPoolExecutor(8) as pool: files=list(pool.map(audit,jobs))
    table(OUT/"audio_inventory.tsv",files)
    data=read(OUT/"jsc_tapes.tsv")
    records=read(OUT/"nara_records.tsv")
    bykey=defaultdict(list)
    for r in files:
        if r["archive"]!="IA":continue
        n=int(r["mission"]); name=Path(r["file"]).stem
        keys={r["key"],name.upper()}
        if m:=re.fullmatch(r"(086|092)-Apollo9_Mission_Audio",name,re.I):
            keys.add(m[1]+"-AAA")
        if m:=re.fullmatch(r"(11-03703)_([1-6])_OF_6",name,re.I):
            keys.add(f"{m[1]}-{m[2]}")
        if re.search(r"Highlights$",name,re.I):keys.add("HIGHLIGHT")
        if name=="EECOM-Loop-During-Accident":keys.add("EECOM")
        for k in keys-{""}:bykey[n,k].append(r)
    spans=defaultdict(list)
    for r in records:
        if "goss" not in r["nara_title"].lower():continue
        ts=re.findall(r"\b\d{3}:\d{2}:\d{2}:\d{2}\b",r["nara_scope"])
        if len(ts)!=2:continue
        a,b=map(nara_get,ts)
        if a is not None and b is not None and 0<b-a<6*3600:
            spans[r["mission"]].append((a,b,r))
    audit_rows=[]
    for r in data:
        n=mission_number(r["mission"]);k=r["key"] or r["jsc_file"].strip("*").upper()
        candidates=bykey[n,k]
        good=[x for x in candidates if x["path"] and x["local_bytes"] and x["payload"] not in ("truncated WAV payload","empty","unrecognized WAV header","WAV data chunk unresolved","truncated published and local MP3")]
        empty=[x for x in candidates if x["status"]=="empty archive object"]
        bad_tracks=[x for x in candidates if x["payload"] in ("truncated WAV payload","truncated published and local MP3") or x in empty]
        unresolved=[x["file"] for x in bad_tracks if not any(Path(y["file"]).stem.lower()==Path(x["file"]).stem.lower() or
                     ("track" not in x["file"].lower() and y["key"]==x["key"] and y["key"]) for y in good)]
        if good:status="partial" if unresolved else "held"
        elif any(x["status"]=="pending" for x in candidates):status="pending"
        elif empty or bad_tracks:status="empty or truncated source"
        else:status="no confirmed IA match"
        if n==15 and k in ("594-AAA","595-AAA","597-AAA","598-AAA"):
            status="duplicate audio under two labels"
            unresolved.append("See apollo15_pcm_signatures.tsv")
        if n==15 and k in ("599-AAA","600-AAA"):
            unresolved.append("Post-splashdown speech outside nominal reel interval; see audio spot checks")
        if n==17 and k=="830-AAA":
            unresolved.append("Local MP3 and IA MP3 both decode to about 121 minutes; IA WAV header declares about 180 minutes")
        a,b=hms(r["jsc_met_start"]),hms(r["jsc_met_end"])
        bytime=[]
        if a is not None and b is not None and a<b:
            bytime=[x for s,e,x in spans[r["mission"]] if s<b and e>a]
        exact=[x for x in records if x["mission"]==r["mission"] and x["key"]==k and x["key"]]
        def names(items):
            return " | ".join(dict.fromkeys(x["nara_local_id"] for x in items))
        audit_rows.append(dict(**r,status=status,ia_files=" | ".join(x["file"] for x in candidates),
            issues=" | ".join(unresolved),selected_other_paths=" | ".join(str(p) for p in alternate[n,k]),
            nara_same_number_candidate=names(exact),nara_get_overlap_candidate=names(bytime),
            nara_digital_get_overlap=names(x for x in bytime if int(x["nara_objects"]))))
    table(OUT/"tape_audit.tsv",audit_rows)


def finish_transfers():
    """Retry any online objects still missing when the bulk collector has exited."""
    report()
    jobs = read(OUT/"audio_sources.tsv")
    for attempt in range(2):
        missing = {r["url"] for r in read(OUT/"audio_inventory.tsv")
                   if r["status"] in ("pending", "error")}
        if not missing:
            return
        print(f"Retrying {len(missing)} outstanding objects, pass {attempt+1}", flush=True)
        collect([r for r in jobs if r["url"] in missing], 4)
        report()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finish-transfers",action="store_true")
    if parser.parse_args().finish_transfers:
        finish_transfers()
    else:
        report()
