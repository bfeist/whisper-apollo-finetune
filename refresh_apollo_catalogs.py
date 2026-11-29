"""Refresh the publisher catalogs used for the Apollo source audit."""
import concurrent.futures as cf
import json
import re
import time
from urllib.parse import urlencode
from acquire_apollo_audio import *
from inventory_common import ia_file_key, nara_queries
from nara_catalog import SITE, RG255
from ia_catalog import SCRAPE

def get(url):
    for attempt in range(4):
        try:
            with open_url(url) as f: return json.load(f)
        except OSError:
            if attempt==3: raise
            time.sleep(attempt+1)

def nara(phrase):
    result=[]
    page=1
    while True:
        url=SITE+"?"+urlencode(dict(q=phrase,ancestorNaId=RG255,typeOfMaterials="Sound Recordings",limit=100,page=page,sort="naId:asc"))
        response=get(url)
        hits=response.get("body",response)["hits"]
        result.extend(h["_source"]["record"] for h in hits["hits"])
        if page*100>=hits["total"]["value"]:break
        page+=1
    return result

def search_nara():
    sets={p:n for n in MISSIONS for p in nara_queries(f"Apollo {n}")}
    docs={}
    counts=[]
    gap_hits=[]
    jsc=read(OUT/"jsc_tapes.tsv")
    ia=read(OUT/"audio_sources.tsv")
    held={(r["mission"],r["key"]) for r in ia if r["archive"]=="IA" and int(r["size"])>0}
    keys=sorted({r["key"] for r in jsc if r["key"] and (str(mission_number(r["mission"])),r["key"]) not in held})
    with cf.ThreadPoolExecutor(3) as ex:
        for phrase,records in zip(sets,ex.map(nara,sets)):
            n=sets[phrase]
            for record in records:
                ident=record["naId"]
                if ident not in docs or mission_of_text(record.get("title",""))==f"Apollo {n}":
                    docs[ident]=(n,record)
            counts.append(dict(mission=n,query=phrase,hits=len(records)))
        for key,records in zip(keys,ex.map(nara,[f'"{k}"' for k in keys])):
            for r in records:
                gap_hits.append(dict(jsc_key=key,naid=r["naId"],local_id=r.get("localIdentifier",""),title=r.get("title",""),objects=len(r.get("digitalObjects") or []),scope=r.get("scopeAndContentNote","")))
            counts.append(dict(mission="",query=key,hits=len(records)))
    # Preserve catalog details of newly found digitizations, and title/scope for physical holdings.
    (OUT/"nara_search.json").write_text(json.dumps(list(docs.values()),ensure_ascii=False),encoding="utf8")
    table(OUT/"nara_queries.tsv",counts)
    table(OUT/"nara_key_hits.tsv",gap_hits)
    print("NARA",len(docs),len(gap_hits))

def refresh_ia():
    url=SCRAPE+"?"+urlencode(dict(q="collection:nasaaudiocollection",fields="identifier,title,collection",count=10000))
    live=get(url)
    if live.get("cursor"):raise ValueError("additional IA pages")
    ids={r["identifier"] for r in live["items"] if not re.match(r"A1[13]_T\d",r["identifier"])
         and mission_number(mission_of_text(r["identifier"]+" "+str(r.get("title","")))) in MISSIONS}
    ids.update(r["item"] for r in read(OUT/"audio_sources.tsv") if r["archive"]=="IA")
    ids.add("Apollo7")
    def item(ident):
        d=get("https://archive.org/metadata/"+ident); meta=d.get("metadata",{})
        a=[]; support=[]
        for f in d.get("files",[]):
            name=f["name"]; url="https://archive.org/download/"+ident+"/"+name
            if name.lower().endswith(tuple(AUDIO)) and f.get("source")!="derivative":
                a.append(dict(key=ia_file_key(name) or ia_file_key(ident),ia_identifier=ident,ia_file=name,
                              ia_title=str(meta.get("title","")),ia_collection="",ia_size=f.get("size",0),ia_md5=f.get("md5",""),ia_url=url))
            if (re.match(r'AS\d\d_(?:TEC|CM[12]?|LM|PAO|PAC)_djvu.xml$',name,re.I) or re.match(r'AS\d\d_PAC.PDF$',name) or name=="NASA-Audio-Archive_Digital-Audio-File_Metadata.pdf"):
                support.append(dict(item=ident,file=name,size=f["size"],md5=f["md5"],url=url))
        return a,support
    files=[];support=[]
    with cf.ThreadPoolExecutor(6) as ex:
        for a,s in ex.map(item,sorted(ids)):
            files.extend(a);support.extend(s)
    table(OUT/"ia_additional.tsv",files);table(OUT/"ia_support.tsv",support)
    print("IA",len(ids),len(files))

if __name__=="__main__":
    with cf.ThreadPoolExecutor(2) as ex:
        for f in [ex.submit(search_nara),ex.submit(refresh_ia)]:f.result()
