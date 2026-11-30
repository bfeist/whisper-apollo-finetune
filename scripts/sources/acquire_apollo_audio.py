"""Inventory Apollo mission reel transfers and acquire missing originals on the Misc share."""
import argparse
import collections
import concurrent.futures
import csv
import hashlib
import json
import os
import msvcrt
from pathlib import Path
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
A15 = ROOT.parent / "Apollo_15"
sys.path[:0] = [str(A15 / "scripts" / x) for x in ("audio_inventory", "00_common")]
import jsc_index
from inventory_common import mission_of_text
from nara_catalog import objects as object_rows
from nara_catalog import row as catalog_row

SHARE = Path("N:/Projects/Apollo/Mission Data")
OUT = ROOT / "inputs/source_material"
CACHE = A15 / ".local/mission_data/audio_inventory"
MISSIONS = [1, *range(4, 18)]
AUDIO = {".wav", ".aif", ".aiff", ".flac", ".mp3", ".m4a"}
NARA_SUPPLEMENT_RECORDS = OUT / "nara_supplement_records.tsv"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def table(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def open_url(url, headers=None):
    safe_url = urllib.parse.quote(url, safe=":/?=&%+@,:;~")
    return urllib.request.urlopen(urllib.request.Request(safe_url, headers=headers or {}), timeout=90)


def mission_number(label):
    match = re.fullmatch(r"Apollo (\d+)", label)
    return int(match[1]) if match else None


def plan():
    jsc = [r for r in jsc_index.parse() if mission_number(r["mission"]) in MISSIONS]
    table(OUT / "jsc_tapes.tsv", jsc)
    files = read(CACHE / "ia_files.tsv")
    extra = OUT / "ia_additional.tsv"
    if extra.exists():
        files.extend(read(extra))
    ia = {}
    for r in files:
        item = r["ia_identifier"]
        if re.match(r"A1[13]_T\d", item):
            continue  # Separate MOCR channel collection, outside the JSC reel sequence.
        mission = mission_number(mission_of_text(item + " " + r["ia_title"]))
        if mission not in MISSIONS:
            m = re.search(r"apollo[ _-]*0?(1[0-7]|[1-9])(?!\d)",item,re.I)
            mission = int(m[1]) if m else None
        if mission in MISSIONS:
            ia[r["ia_url"]] = (mission,r)
    lossless = {(n,r["ia_identifier"],Path(r["ia_file"]).stem.casefold()) for n,r in ia.values()
                if Path(r["ia_file"]).suffix.lower() != ".mp3" and int(r["ia_size"] or 0)}
    jobs = []
    for n,r in ia.values():
        name = Path(r["ia_file"]).name
        if (name.lower().endswith(".mp3") and (n,r["ia_identifier"],Path(name).stem.casefold()) in lossless):
            continue
        jobs.append(dict(mission=n,archive="IA",item=r["ia_identifier"],key=r["key"],file=name,
                         url=r["ia_url"],size=int(r["ia_size"] or 0),md5=r["ia_md5"],sha256=""))
    records = [r for r in read(CACHE / "nara_records.tsv") if mission_number(r["mission"]) in MISSIONS]
    objects = json.loads((CACHE / "nara_objects.json").read_text(encoding="utf8"))
    live = OUT / "nara_search.json"
    if live.exists():
        byid = {str(r["nara_naid"]):r for r in records}
        for mission, record in json.loads(live.read_text(encoding="utf8")):
            row = catalog_row(record)
            naid = str(row["nara_naid"])
            old = byid.get(naid,{})
            byid[naid] = dict(mission=old.get("mission",f"Apollo {mission}"),**row,nara_queries=old.get("nara_queries",f'"Apollo {mission}"'))
            if record.get("digitalObjects"):
                objects[row["nara_local_id"]] = object_rows(record)
        records = list(byid.values())
    if NARA_SUPPLEMENT_RECORDS.exists():
        byid = {str(r["nara_naid"]): r for r in records}
        for r in read(NARA_SUPPLEMENT_RECORDS):
            byid.setdefault(r["nara_naid"], r)
        records = list(byid.values())
    table(OUT / "nara_records.tsv", records)
    a15 = {r["file"].lower():r for r in read(CACHE / "a15_nara_downloads.tsv")}
    for r in records:
        n = mission_number(r["mission"])
        item = r["nara_local_id"]
        for o in objects.get(item,[]):
            name = o["name"]
            if Path(name).suffix.lower() in AUDIO:
                jobs.append(dict(mission=n,archive="NARA",item=item,key=r["key"],file=name,url=o["url"],
                                 size=o["size"],md5="",sha256=a15.get(name.lower(),{}).get("sha256","")))
    extra_plan = OUT / "audio_supplement_plan.tsv"
    if extra_plan.exists():
        supplements = read(extra_plan)
        verified_nara = {r["url"]: r for r in supplements if r["archive"] == "NARA"}
        jobs = [verified_nara.get(j["url"], j) for j in jobs]
        included = {r["url"] for r in jobs}
        jobs.extend(r for r in supplements if r["url"] not in included)
    table(OUT / "audio_sources.tsv",jobs)
    return jobs


def digest(path, algorithm):
    checksum = hashlib.new(algorithm)
    with path.open("rb", buffering=0) as stream:
        while block := stream.read(8 * 1024 * 1024):
            checksum.update(block)
    return checksum.hexdigest()


def transfer(j, dest, expected, checksum, algo, source=None):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    partial = dest.with_name(dest.name+".acquiring")
    for attempt in range(5):
        have = partial.stat().st_size if partial.exists() else 0
        try:
            if have > expected:
                partial.unlink()
                have = 0
            if source:
                shutil.copyfile(source,partial)
            elif have < expected:
                # Keep SMB writes large and resume from the last fully received range.
                # Each response is bounded, including on hosts without range support.
                url = j["url"]
                with partial.open("ab") as sink:
                    while have < expected:
                        end = min(have + 32 * 1024 * 1024, expected) - 1
                        with open_url(url,{"Range": f"bytes={have}-{end}"}) as response:
                            if response.status == 200:
                                sink.seek(0)
                                sink.truncate()
                                shutil.copyfileobj(response,sink,8*1024*1024)
                                break
                            if response.headers.get("Content-Range","") != f"bytes {have}-{end}/{expected}":
                                raise IOError("remote size or returned byte range changed")
                            block = response.read(end-have+1)
                            if len(block) != end-have+1:
                                raise IOError("incomplete range response")
                            sink.write(block)
                            url = response.url
                            have = end+1
            if partial.stat().st_size != expected:
                raise IOError(f"received {partial.stat().st_size} of {expected}")
            if dest.suffix.lower() in AUDIO:
                with partial.open("rb") as media:
                    prefix = media.read(1024).lower().lstrip()
                if prefix.startswith((b"<!doctype html",b"<html",b"<?xml")):
                    partial.unlink()
                    raise ValueError("archive returned a web page instead of audio")
            h = digest(partial,algo)
            if checksum and h != checksum:
                partial.unlink()
                raise IOError("remote digest mismatch")
            partial.rename(dest)
            return h
        except (OSError,ValueError) as exc:
            if attempt == 4:
                raise
            time.sleep(1+attempt*2)


def repair_original(job, path, original_stat, size, checksum, algorithm, source=None):
    if not checksum or len(bytes.fromhex(checksum)) != hashlib.new(algorithm).digest_size:
        raise ValueError(f"Missing or invalid publisher checksum for {path}")
    staging = path.with_name(path.name + ".repair")
    if staging.exists():
        if staging.stat().st_size != size or digest(staging, algorithm) != checksum:
            raise ValueError(f"Unverified staging file: {staging}")
    else:
        transfer(job, staging, size, checksum, algorithm, source)
    for attempt in range(5):
        current = path.stat()
        if (current.st_size, current.st_mtime_ns, current.st_ino) != (
            original_stat.st_size, original_stat.st_mtime_ns, original_stat.st_ino
        ):
            raise RuntimeError(f"Original changed during repair: {path}")
        try:
            staging.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(attempt + 1)


def collect(jobs,workers):
    # Windows releases the byte-range lock if a worker is interrupted.
    with (OUT / "acquisition.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as exc:
            raise RuntimeError("Another Apollo audio acquisition is active") from exc
        try:
            collect_locked(jobs,workers)
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)


def collect_locked(jobs,workers):
    index = collections.defaultdict(list)
    for n in MISSIONS:
        root = SHARE / f"Apollo {n}" / "Audio"
        for p in root.rglob("*"):
            if p.suffix.lower() in AUDIO:
                index[n,p.name.lower()].append(p)
    history = {}
    log_path = OUT / "audio_receipts.jsonl"
    if log_path.exists():
        with log_path.open(encoding="utf8") as stream:
            for line in stream:
                r = json.loads(line)
                if r["path"] and r["status"] in ("copied","downloaded","held and verified","repaired in place"):
                    history[r["url"]] = r
    offline = {r["nara_local_id"] for r in read(OUT / "nara_records.tsv") if r["nara_objects"]=="0"}
    archival_nara = set()
    if NARA_SUPPLEMENT_RECORDS.exists():
        archival_nara = {(mission_number(r["mission"]), r["nara_local_id"])
                         for r in read(NARA_SUPPLEMENT_RECORDS)}
    selected = read(ROOT / "inputs/sg_runs/sources.tsv")
    sg = collections.defaultdict(list)
    for row in selected:
        if row["format"].lower() == "mp3":
            n = int(row["mission"])
            path = SHARE / f"Apollo {n}" / "Audio" / row["relative_path"]
            if path.is_file() and path.stat().st_size == int(row["size"]) > 0:
                sg[n,row["reel"]].append(path)
    seen = {}
    pending = []
    for j in jobs:
        n = int(j["mission"])
        size = int(j["size"])
        receipt = history.get(j["url"])
        if receipt and Path(receipt["path"]).is_file() and Path(receipt["path"]).stat().st_size == int(receipt["size"]):
            continue
        group = (n,j["archive"],j["md5"] or j["url"])
        if group in seen and size:
            pending.append((j,"alias",seen[group]))
            continue
        seen[group] = j["url"]
        pending.append((j,"",""))
    def one(entry):
        j, alias, alias_url = entry
        n,name = int(j["mission"]),j["file"]
        result = dict(j, status="", path="", digest="", detail="")
        try:
            if alias:
                return dict(result,status="same archive digest",detail=alias_url)
            expected = int(j["size"])
            if not expected:
                return dict(result,status="empty archive object")
            na = j["archive"] == "NARA"
            if n == 17 and not na and Path(name).suffix.lower() == ".wav":
                encoded = sg[n,j["key"]] or index[n,Path(name).with_suffix(".mp3").name.lower()]
                if encoded:
                    return dict(result,status="held as MP3",path=str(encoded[-1]),detail=" | ".join(map(str,encoded)))
            if not na and sg[n,j["key"]] and Path(name).suffix.lower() == ".wav" and not any(p.stat().st_size == expected for p in index[n,name.lower()]):
                candidates = sg[n,j["key"]]
                return dict(result,status="held as MP3",path=str(candidates[-1]),detail="Existing reconstruction catalog: " + " | ".join(map(str,candidates)))
            algo = "sha256" if na else "md5"
            checksum = j[algo]
            if na and j["item"] in offline:
                return dict(result,status="catalog only",detail="Live NARA record lists no digital object")
            if na:
                with urllib.request.urlopen(urllib.request.Request(j["url"],method="HEAD"),timeout=60) as head:
                    if "text/html" in head.headers.get("Content-Type","").lower():
                        return dict(result,status="catalog only",detail="Catalog object URL returned HTML")
                    expected = int(head.headers.get("Content-Length") or expected)
                    checksum = head.headers.get("x-amz-meta-sha256") or checksum
            result.update(size=expected)
            result[algo] = checksum
            existing = index[n,name.lower()]
            mismatches = {}
            for path in existing:
                stat = path.stat()
                if stat.st_size == expected:
                    if na and checksum and digest(path,algo) != checksum:
                        mismatches[path] = stat
                        continue
                    return dict(result,status="held and verified" if na and checksum else "held by name and size",
                                path=str(path),digest=checksum if na else "")
            root = SHARE / f"Apollo {n}" / "Audio"
            target = root / ("NARA" if na else "Internet Archive")
            if na:
                if (n, j["item"]) in archival_nara:
                    target /= "non-flight"
                target /= j["item"]
            dest = target / name
            if dest in mismatches or (mismatches and len(existing) == 1):
                path = dest if dest in mismatches else existing[0]
                repair_original(j,path,mismatches[path],expected,checksum,algo)
                return dict(result,status="repaired in place",path=str(path),digest=checksum)
            if dest.exists() or any(p.name.casefold()==name.casefold() for p in existing):
                dest = target / ("archive_originals" if na else j["item"]) / name
            if dest.exists() and dest.stat().st_size==expected and digest(dest,algo)==checksum:
                return dict(result,status="held and verified",path=str(dest),digest=checksum)
            source = Path("F:/Apollo_15_data/raw/audio/NARA")/j["item"]/name if na and n==15 else None
            source = source if source and source.is_file() else None
            h = transfer(j,dest,expected,checksum,algo,source)
            return dict(result,status="copied" if source else "downloaded",path=str(dest),digest=h)
        except Exception as e:
            return dict(result,status="error",detail=str(e))
    with concurrent.futures.ThreadPoolExecutor(workers) as pool, (OUT / "audio_receipts.jsonl").open("a",encoding="utf8",buffering=1) as log:
        # Start the small, missing originals first. Held files have negligible cost.
        pending.sort(key=lambda x:int(x[0]["size"]))
        for future in concurrent.futures.as_completed([pool.submit(one,x) for x in pending]):
            r=future.result()
            log.write(json.dumps(r,ensure_ascii=False)+"\n")
            if r["status"] in ("error","downloaded","copied"):
                print(r["mission"],r["file"],r["status"],r["detail"],flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only",action="store_true")
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--from-plan",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    jobs=read(OUT/"audio_sources.tsv") if args.from_plan else plan()
    if not args.plan_only:
        collect(jobs,args.workers)
