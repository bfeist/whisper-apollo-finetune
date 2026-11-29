"""Verify pre-existing IA originals and repair checksum mismatches at their original paths."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from acquire_apollo_audio import *


def verify_existing():
    log=OUT/"existing_ia_checksums.jsonl"
    previous={}
    if log.exists():
        previous={r["url"]:r for r in map(json.loads,log.open(encoding="utf8"))}
    jobs=[r for r in read(OUT/"audio_inventory.tsv") if r["archive"]=="IA" and r["path"] and
          r["status"] in ("held by name and size","held and verified","repaired in place") and int(r["local_bytes"])==int(r["size"]) and int(r["size"])>0]
    jobs.sort(key=lambda r:(r["file"]!="919-AAC.wav",r["path"].casefold()))
    def check(r):
        p=Path(r["path"])
        stat=p.stat()
        last=previous.get(r["url"])
        if (last and last["status"] in ("verified","recovered") and Path(last["path"])==p
                and last["local_md5"]==r["md5"] and last["mtime_ns"]==stat.st_mtime_ns
                and int(last["bytes"])==stat.st_size):
            return None
        h=digest(p,"md5")
        result=dict(mission=r["mission"],item=r["item"],file=r["file"],url=r["url"],path=str(p),bytes=stat.st_size,
                    mtime_ns=stat.st_mtime_ns,expected_md5=r["md5"],local_md5=h,status="verified",recovered_path="",checked=datetime.now(timezone.utc).isoformat())
        if p.stat().st_mtime_ns!=stat.st_mtime_ns:
            raise RuntimeError(f"File changed during verification: {p}")
        if h!=r["md5"]:
            repair_original(r,p,stat,int(r["size"]),r["md5"],"md5")
            result.update(status="recovered",recovered_path=str(p),local_md5=r["md5"],
                          previous_md5=h,mtime_ns=p.stat().st_mtime_ns)
        return result
    with ThreadPoolExecutor(4) as ex,log.open("a",encoding="utf8",buffering=1) as f:
        pending={ex.submit(check,r):r for r in jobs}
        for future in as_completed(pending):
            try:
                result=future.result()
            except Exception as e:
                r=pending[future]
                result=dict(mission=r["mission"],item=r["item"],file=r["file"],url=r["url"],path=r["path"],bytes=r["local_bytes"],
                            mtime_ns=0,expected_md5=r["md5"],local_md5="",status=str(e),recovered_path="",checked=datetime.now(timezone.utc).isoformat())
            if result:
                print(json.dumps(result),file=f)
                if result["status"]!="verified":print(result["file"],result["status"],flush=True)


if __name__=="__main__":verify_existing()
