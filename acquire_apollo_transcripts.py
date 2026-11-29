"""Snapshot the indexed AFJ and ALSJ chapters, original voice transcripts and source indexes."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import hashlib
from pathlib import Path
import re
import time
from urllib.parse import urljoin, urlsplit
from bs4 import BeautifulSoup
import pymupdf
from acquire_apollo_audio import SHARE, OUT, open_url, table

BASE = "https://apollojournals.org/"
jobs = {}
rows = {}


def add(n, journal, role, url, parent="", order=0, title=""):
    jobs.setdefault(url, dict(mission=n,journal=journal,role=role,order=order,title=title,
                              index_url=parent,url=url))


def fetch(j):
    n,journal,url = j["mission"],j["journal"],j["url"]
    root = SHARE / f"Apollo {n}" / "Transcripts" if n else OUT
    folder = "original_docs" if j["role"]=="PDF" else journal
    name = Path(urlsplit(url).path).name
    try:
        for attempt in range(4):
            try:
                with open_url(url) as response:
                    data,final=response.read(),response.url
                break
            except OSError:
                if attempt==3: raise
                time.sleep(attempt+1)
        h=hashlib.sha256(data).hexdigest()
        dest=root/folder/name
        pages=""
        if j["role"]=="PDF":
            if b"%PDF-" not in data[:1024]:
                raise ValueError("response does not contain a PDF header")
            with pymupdf.open(stream=data,filetype="pdf") as doc:
                pages=len(doc)
            # Reuse the exact edition where it already lives in the mission folder.
            for candidate in list(root.parent.glob(name))+list(root.rglob(name)):
                if candidate.is_file() and candidate.stat().st_size==len(data) and hashlib.sha256(candidate.read_bytes()).hexdigest()==h:
                    dest=candidate
                    break
        elif not re.search(br"<(?:html|head|body)\b",data[:12000],re.I):
            raise ValueError("response does not contain an HTML document")
        dest.parent.mkdir(exist_ok=True,parents=True)
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()!=h:
            dest=dest.with_name(dest.stem+"-"+h[:12]+dest.suffix)
        if not dest.exists():
            tmp=dest.with_name(dest.name+".acquiring")
            tmp.write_bytes(data)
            tmp.rename(dest)
        return dict(j,final_url=final,path=str(dest),date=date.today().isoformat(),bytes=len(data),sha256=h,pages=pages,status="held"),data
    except Exception as e:
        return dict(j,final_url="",path="",date=date.today().isoformat(),bytes=0,sha256="",pages="",status=str(e)),b""


def snapshot():
    for n in range(7,18):
        add(n,"AFJ","index",urljoin(BASE,f"afj/ap{n:02}fj/index.html"))
        if n>=11:
            for name in [f"a{n}.html",f"a{n}trans.html"]:
                add(n,"ALSJ","index",urljoin(BASE,f"alsj/a{n}/{name}"))
    for kind in ("TEC","CM","PAO","LM","GeologyVoiceTranscripts"):
        add(0,"ALSJ","series index",urljoin(BASE,f"alsj/alsj-{kind}.html"))
    with ThreadPoolExecutor(8) as pool:
        for j,data in pool.map(fetch,list(jobs.values())):
            url,n=j["url"],j["mission"]
            rows[url]=j
            if not data: continue
            html=data.decode("latin1")
            if url.endswith(f"/a{n}.html") and n!=13:
                html=html[html.index("The Journal"):html.index("Background Material")]
            soup=BeautifulSoup(html,"html.parser")
            for order,a in enumerate(soup.select("a[href]"),1):
                href=a["href"].strip().split("#")[0]
                child=urljoin(url,href)
                title=a.get_text(" ",strip=True)
                if href.lower().endswith(".pdf") and (j["role"]=="series index" or url.endswith("trans.html")):
                    m=re.search(r"(?:AS|Apollo|a)0?(\d{1,2})",Path(href).name,re.I)
                    add(n or int(m[1]),"ALSJ","PDF",child,url,order,title)
                elif j["journal"]=="AFJ" and re.fullmatch(r"(?:\d|a7_\d|as10-(?:day|prep)).*\.html",href,re.I):
                    add(n,"AFJ","chapter",child,url,order,title)
                elif url.endswith(f"/a{n}.html") and n!=13 and re.fullmatch(fr"a{n}[.-][\w.-]+\.html",href):
                    add(n,"ALSJ","chapter",child,url,order,title)
        for j,_ in pool.map(fetch,[j for u,j in jobs.items() if u not in rows]):
            rows[j["url"]]=j
    table(OUT/"transcript_sources.tsv",list(rows.values()))
    for j in rows.values():
        if j["status"]!="held": print(j["url"],j["status"])


if __name__=="__main__":
    snapshot()
