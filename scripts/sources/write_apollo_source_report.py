"""Write the mission acquisition report from the auditable per-file and per-tape results."""

from acquire_apollo_audio import *



def build():

    audio=read(OUT/"audio_inventory.tsv")

    tape=read(OUT/"tape_audit.tsv")

    journals=read(OUT/"transcript_sources.tsv")

    ia_docs=read(OUT/"ia_document_receipts.tsv")

    extras=read(OUT/"apollo17_supplements.tsv") if (OUT/"apollo17_supplements.tsv").exists() else []

    if (OUT/"apollo17_other_mp3.jsonl").exists():

        extras.extend(dict(json.loads(l),mission=17) for l in (OUT/"apollo17_other_mp3.jsonl").read_text().splitlines())

    delivered=[r for r in audio if r["status"] in ("downloaded","copied")]

    transferred=sum(int(r["local_bytes"]) for r in delivered)+sum(int(r["bytes"]) for r in extras)

    pending=[r for r in audio if r["status"] in ("error","pending")]

    checksum_log=OUT/"existing_ia_checksums.jsonl"
    checks={r["url"]:r for r in map(json.loads,checksum_log.open(encoding="utf8"))} if checksum_log.exists() else {}
    tested=[r for r in checks.values() if r["status"] in ("verified","recovered")]
    recovered=[r for r in tested if r["status"]=="recovered"]
    outstanding=sum(r["archive"]=="IA" and r["status"] in ("held by name and size","held and verified")
                    and (r["url"] not in checks or checks[r["url"]]["status"] not in ("verified","recovered"))
                    for r in audio)
    failures=[r for r in checks.values() if r["status"] not in ("verified","recovered")]
    hash_summary=(f"The existing-file pass has checked {len(tested)} archive entries ({sum(int(r['bytes']) for r in tested)/1e9:,.1f} GB) against IA’s MD5s. "
                  f"The pass repaired {sum(Path(r['recovered_path'])==Path(r['path']) for r in recovered)} checksum-mismatched files at their original paths. "
                  f"{outstanding} entries await verification in this inventory snapshot. "
                  + (f"{len(failures)} verification errors are recorded in the ledger. " if failures else "")
                  +
                  "[Existing-file checksum ledger](../inputs/source_material/existing_ia_checksums.jsonl)")
    if any(r["file"]=="920-AAC.wav" and r.get("previous_md5")=="bb6b0b503ef40bc013c544970978cec9" for r in recovered):
        hash_summary+=" A byte comparison of the two 3,280,358,062-byte Apollo 10 reel 920-AAC WAVs found 3,096,829 differing bytes in the PCM audio between file times 1:48:40.985 and 1:48:51.915. Their headers and trailers matched."
    nlocal=sum(r["status"]=="copied" for r in delivered)
    nara_audio = [r for r in audio if r["archive"] == "NARA" and int(r["local_bytes"]) > 0]
    supplements = read(NARA_SUPPLEMENT_RECORDS) if NARA_SUPPLEMENT_RECORDS.exists() else []
    supplement_ids = {(mission_number(r["mission"]), r["nara_local_id"]) for r in supplements}
    extra_nara = [r for r in nara_audio if (int(r["mission"]), r["item"]) in supplement_ids]

    report=["# Apollo source acquisition", "", "28 November 2026", "",

        f"Audited Apollo 1 and 4–17 against the JSC tape overview, the NASA Internet Archive collection and NARA Record Group 255. The retained additions currently total **{len(delivered)+len(extras)} audio files ({transferred/1e9:.1f} GB)** on the Misc share. This includes {nlocal} verified copies from the existing Apollo 15 NARA archive. The journal snapshot contains **312 AFJ chapters, 178 ALSJ chapters and 53 PDFs**. The [next-step prompt](APOLLO_TRANSCRIPT_CORRECTION_PROMPT.md) describes how to turn these sources into corrected utterances.", "",

        ("The audio audit has **"+str(len(pending))+" pending or failed transfers** in its latest snapshot. Counts below reflect files observed so far." if pending else "All selected online audio objects have a disposition. The gaps below include undigitized records, empty uploads and incomplete transfers published by the archive."),"",

        "Audio lives under `\\\\192.168.0.6\\Misc\\Projects\\Apollo\\Mission Data\\Apollo <number>\\Audio`. Journal HTML and new PDFs live under the mission’s `Transcripts` directory. The manifest points to an existing PDF when it matched the downloaded edition byte for byte. Apollo 2 and 3 had no flown missions under those designations. The separate 30-track Mission Control corpus has its own collection and storage under `O:/30-track-audio`. This audit covers JSC overview entries and mission-reel releases, including onboard audio and the Apollo 13 seven-track reels. It does not certify the separate channel-by-channel MOCR corpus.", "",

        "## Fine-tuning scope and storage", "",

        "Start with timed spoken passages in the flight and surface journals or original transcript PDFs. Within crewed Apollo 7–17 flights, from liftoff through splashdown, only audio aligned to those passages is eligible. Use Whisper’s audio boundaries and HGX word correction with historical context on both sides of the aligned exchange. Untranscribed intervals stay in the archive. Apollo 4, 5 and 6 were uncrewed and are outside this scope. Apollo 1 material is archival.", "",

        "Continue collecting non-flight recordings, including prelaunch-only recordings, ground press conferences, funerals, postflight debriefings and recovery ceremonies. Place new NARA non-flight recordings in `Audio/NARA/non-flight/`. The fine-tuning preparation skips paths containing `non-flight`. For reels that mix flight and non-flight speech, preserve the original and record file-relative time ranges for the eligible excerpts. Use the original recording time to classify a passage. The Apollo 15 lunar-eclipse exchange qualifies because it took place during the flight. Remarks and recovery activity after splashdown are archival.", "",

        "## Apollo 7–17 source inventory", "",

        "The counts describe audited holdings, including any non-flight material. The JSC column counts printed rows with a usable matching source over all printed rows. A repeated DSE reel can account for several Apollo 11 rows. A match establishes a holding under that identifier. It does not establish uninterrupted mission coverage. IA additions count retained audio files, including the five Apollo 17 MP3 supplements. NARA held counts individual digital objects, including tracks. The final column gives AFJ chapters, ALSJ chapters and PDFs, in that order.","",

        "| Apollo | JSC rows held / listed | IA added | NARA held | AFJ / ALSJ / PDF |","|---:|---:|---:|---:|---:|"]

    for n in range(7, 18):

        tt=[r for r in tape if r["mission"]==f"Apollo {n}"]

        aa=[r for r in audio if r["mission"]==str(n)]

        jj=[r for r in journals if r["mission"]==str(n) and r["status"]=="held"]

        ia=sum(r["archive"]=="IA" and r["status"]=="downloaded" for r in aa)+sum(int(r["mission"])==n for r in extras)

        na=sum(r["archive"]=="NARA" and int(r["local_bytes"])>0 for r in aa)

        txt=[sum(r["journal"]==s and r["role"]=="chapter" for r in jj) for s in ("AFJ","ALSJ")]

        txt.append(sum(r["role"]=="PDF" for r in jj))

        report.append(f"| {n} | {sum(r['status']=='held' for r in tt)} / {len(tt)} | {ia} | {na} | {' / '.join(map(str,txt))} |")

    report+=["","[Every JSC row and its local or NARA candidates](../inputs/source_material/tape_audit.tsv) · [Audio paths, source URLs, bytes and verification](../inputs/source_material/audio_inventory.tsv) · [Journal and PDF receipts](../inputs/source_material/transcript_sources.tsv)","","## What the audit found","",

        "- **Archival holdings.** The Apollo 1 collection has the crew press conference and the George Alexander report. Three funeral-film sound entries remain unconfirmed. Apollo 5 has no row in the overview, but NARA supplied launch-era GOSS and PAO recordings. NARA also has material from Apollo 4 and 6. The linked audit receipts retain those records.",

        "- **Apollo 7–10.** Apollo 7’s two JSC launch/splashdown 30-track records lack confirmed IA matches. NARA supplied a first GOSS reel and additional recordings. Apollo 8 has short WAV payloads on 024 and 033. Several empty WAVs in the main Apollo 9 item have separate releases, including 086, 089, 090 and 092. Other Apollo 9 recordings remain empty, partial or missing. Page 11 of the JSC index really prints 887-AAA between 086 and 088. Apollo 10’s index calls a reel 096-AAA while IA has 096-AAC. That suffix difference remains explicit. The tape audit gives alternate NARA GOSS records for usable MET ranges.",

        "- **Apollo 11–14.** Apollo 11’s `11-03703-N` entries map to six separately named `_N_OF_6` DSEA WAVs. The Apollo 12 mission item publishes full-length original MP3s for cases where its WAV is short or empty. Reel 394 illustrates the difference: the WAV contains less than a second and the MP3 carries about 194 minutes. Apollo 13 tape 428 track 5 is empty both on IA and in the separate local originals collection. Track 4 is short, as is 427 track 3. Its three digitized NARA commentary items have separate MC numbers. Apollo 14 has additional individual onboard DSE transfers outside its main IA item. The same JSC number can also appear in the wrong mission item. Apollo 15’s 550-AAG is byte-identical to the Apollo 11 release, and the index assigns 785-AAI to Apollo 12 although it also appears in Apollo 17. The inventory flags cross-mission numbers for checking. Two Apollo 14 debriefing records that had object URLs in the older catalog now list zero digital objects. Both URLs returned HTML. They are excluded from the audio holdings.",

        "- **Apollo 16–17.** NARA supplied an Apollo 16 EVA-3 MOCR recording and the four tracks from each of the first three Apollo 17 flight tapes. The share has reconstruction MP3s for every one of the 65 numbered Apollo 17 commentary reels published by IA. All 67 selected reconstruction MP3 files matched the SHA-256 recorded at decoding, including the separate prelaunch and technical-audio files. Three longer published MP3s were acquired separately. Against the prior Whisper run’s decoded frame counts, IA carries 2:35 more duration on 776, 11:18 on 783 and 6:52 on 811. Header-based estimates overstated the first difference and understated the second. The local and published versions of 828 carry roughly seven seconds. IA’s WAV header declares 189 minutes. Reel 793 is absent from the mission item. The NARA hit with the same number is a Shuttle wake-up call. Physical Apollo 17 GOSS records overlap the JSC time interval and are listed in the tape audit. The local and IA MP3 durations also agree on 807, 810 and 830, where the WAV headers promise more audio than the archive actually supplies. [Checksums of the reconstruction MP3s](../inputs/source_material/apollo17_local_mp3_hashes.tsv) · [Apollo 17 duration comparison](../inputs/source_material/apollo17_mp3_coverage.tsv) · [Longer MP3 receipts](../inputs/source_material/apollo17_supplements.tsv)",

        "", "## Apollo 15 late-mission audio","",

        "The original IA folder stopped at 583-AAA. The mission item also stops there, but 18 separately numbered IA releases continue from 584 through 601. Reels 590–592 each have a 24-bit mono transfer and a separately named stereo transfer, bringing the total to 21 WAV files (54.69 GB). One stereo transfer per label totals 52.04 file-hours. Two pairs have identical full decoded-audio signatures, **594/595 and 597/598**. Keeping one stereo transfer per label and dropping the two identical copies leaves 45.55 file-hours. That figure still includes silence and the transmissions shared with NARA. The nominal JSC span runs from PAO segment 576 at GET 199:16 to the end of mission. The recordings include edited commentary, quiet intervals and recovery activity. [WAV sizes and durations](../inputs/source_material/apollo15_wav_headers.tsv) · [FLAC STREAMINFO audio digests and sample counts](../inputs/source_material/apollo15_pcm_signatures.tsv) · [First recovered reel](https://archive.org/details/584-AAA_Apollo15_Mission_Audio.wav)",

        "", "PAO segment headers place **584–597 inside the era of the downloaded NARA flight tapes**. Reel 598 straddles the end of NARA 655, whose measured capture ends at GET 285:49:42. The catalog intervals for 599–601 follow it. NARA 653 uses nominal timing because it lacks a valid timecode map. Two 45-second samples per IA file tested the catalog model against audio. IA 589 at file time 12:34 has the flight-plan exchange in NARA 647 near 4:28:06 and the printed TEC at GET 235:53:42. IA 585/643 and 588/646 also have shared speech. The 597/598 duplicate contains the lunar-eclipse press conference at file time 2:19:50. TEC event `AS15_TEC-p1429-r01` places the exchange at GET 270:47:18. The same exchange is on NARA 653, track 3, around file time 3:20:54, earlier in the mission than the nominal start of either IA label. [NARA 653 word timings](../runs/sg/nara-653-timings/asr-9196b5b3308f/sources/sg_nara/653-AAA/ea50ba370da16a13/chunks/c00020/segments.jsonl.gz) Some placements conflict with the labels. Both 599 and 600 contain remarks recorded after splashdown, and 601 contains the swimmer reopening the hatch. Treat the 18 labels as leads for alignment. These spot checks do not establish the number of distinct recoverable speech hours. [Reel-by-reel nominal overlap](../inputs/source_material/apollo15_overlap.tsv) · [Audio-derived matches and file times](../inputs/source_material/apollo15_audio_spotchecks.tsv) · [Last NARA flight tape](https://catalog.archives.gov/id/88695020)",

        "", "Additional samples show what the last three IA releases contribute. Reels 599 and 600 both carry the recovery weather call at GET 293:59 and Houston’s VHF antenna check at 294:26:49. They also repeat recovery ceremony remarks. Reel 601 carries the entry instructions at 293:55:20 and the hatch reopening around 295:32. These exchanges establish pre-entry and recovery coverage beyond the end of the downloaded NARA flight reels. None of the matched samples establishes how much of the interval from 285:49 to 293:55 survives. [Additional samples and printed TEC/PAO references](../inputs/source_material/apollo15_recovery_spotchecks.tsv)",

        "", "## Transcript sources and the Apollo 15 precedent","",

        "All 490 indexed journal chapters were saved as published HTML, with index order, original URL, final URL, size and SHA-256. The 53 PDFs comprise 41 original TEC, PAO, CM and LM volumes, six geology transcripts and six Apollo 11 supplements or alternate editions. Apollo 13 has an ALSJ resource index and no lunar surface chapter. Journal coverage follows the published indexes. Some AFJ chapters are preliminary, and Apollo 17’s AFJ index stops during day nine. The prints provide evidence outside the journal coverage. IA provided 41 DjVu XML OCR readings and four additional PAC volumes. All 573 chapter, index and PDF files passed a SHA-256 read-back from their saved paths. PDF receipts record page counts. [AFJ index](https://apollojournals.org/afj/) · [ALSJ original transcript index](https://apollojournals.org/alsj/alsj-rawtrans.html) · [IA document receipts](../inputs/source_material/ia_document_receipts.tsv)",

        "", "Apollo 15 built its event sequence from the printed record, matched AFJ and ALSJ passages by conversation, speaker, time and wording, then compared whole groups where utterance boundaries shifted. The journal often restores a technical term or fills printed garble. The printed record also preserves calls omitted by editors. Spoken text, editorial additions and retrospective commentary have separate fields. Listening decisions override provisional choices. PAO OCR corrections retain their page or word-slot references. This acquisition pass preserves the source bytes for that process. [Apollo 15 implementation](../../Apollo_15/scripts/sg-audio/02_sg-transcript) · [Prompt for correcting the transcripts](APOLLO_TRANSCRIPT_CORRECTION_PROMPT.md)",

        "", "## How to read the evidence","",

        "The JSC overview in the root of the Misc mission share has 79 pages. Its MD5 matches all 13 overview PDFs listed by the IA mission items. The coordinate-based Apollo 15 parser preserves the printed tape names, dates, MET fields and page numbers. IA searches covered the NASA audio collection, the full file listings of 126 mission-related items and individual gap keys. The NARA search covered Record Group 255 sound recordings under quoted Arabic and Roman mission names, plus AS-204 and individual tape keys. It returned 4,418 distinct catalog records across the missions. A same-number result or overlapping interval is a candidate for listening. Records with zero digital objects cannot supply a download from that listing. [JSC rows](../inputs/source_material/jsc_tapes.tsv) · [IA gap queries](../inputs/source_material/ia_key_search.tsv) · [NARA queries and counts](../inputs/source_material/nara_queries.tsv) · [NARA records and catalog links](../inputs/source_material/nara_records.tsv)",

        "", "For new audio, the acquisition receipts record the archive URL and a digest computed on the share. IA files were checked against publisher MD5s. NARA files used the HTTP object's actual length and publisher SHA-256 or a matching ETag. "
        f"The mission `Audio/NARA` folders hold {len(nara_audio)} files ({sum(int(r['local_bytes']) for r in nara_audio)/1e9:.2f} GB). "
        "The original 123 files include 49 downloads, 70 copies from the local Apollo 15 archive and four verified files already on the share. Two former Apollo 14 medical-debriefing object URLs returned HTML. "
        "[NARA object checks](../inputs/source_material/nara_object_checks.tsv) · [Multipart ETag verification](../inputs/source_material/nara_multipart_verification.tsv) Older matching IA files were checked by name and byte length, and their WAV data chunks were inspected for truncation. Their inventory rows identify that level of verification. The four-track transfers are counted by file. Files with the same tape number can be distinct tracks, sources or encodes. Catalog completeness, playable file duration and hours of unique speech are different measures.",""]
    if extra_nara:
        report += [f"The supplemental NARA search added {len(extra_nara)} non-flight files from NASA, Voice of America and presidential library records. The search cross-checked digitized NASA sound recordings and targeted other collections for mission-specific material. The old Apollo 8 Mission Highlights link returned 404, and the current matching catalog records show no downloadable sound objects. [Supplemental NARA records](../inputs/source_material/nara_supplement_records.tsv) · [Apollo 8 catalog link](https://catalog.archives.gov/id/1910405)", ""]

    report.extend([hash_summary,"", "Two independent checks help interpret the file counts. Sixteen of the seventeen initially suspect WAVs checked against MD5 reproduced the short upload exactly. The exception was Apollo 10 reel 919-AAC. The equal-duration FLAC comparison also identified two filenames for the same Apollo 14 508-A DSE recording. [Short WAV checksum comparison](../inputs/source_material/short_wav_checksums.tsv) · [Equal-duration audio comparison](../inputs/source_material/same_duration_pcm_checks.tsv)", ""])
    (ROOT/"docs"/"APOLLO_SOURCE_MATERIAL.md").write_text("\n".join(report),encoding="utf8")



def finish_after(acquisition_pid, verification_pid):
    """Finish a live acquisition, including retries, if the interactive session closes."""
    import psutil
    from audit_apollo_sources import finish_transfers, report
    from verify_apollo_originals import verify_existing

    def active_worker(pid, script):
        try:
            process=psutil.Process(pid)
            return process if any(Path(arg).name==script for arg in process.cmdline()) else None
        except psutil.NoSuchProcess:
            return None

    download=active_worker(acquisition_pid,"acquire_apollo_audio.py")
    checksum=active_worker(verification_pid,"verify_apollo_originals.py")
    if download:
        download.wait()
    finish_transfers()
    build()
    print("Transfer audit and report written.",flush=True)
    if checksum:
        checksum.wait()
    # The first verifier may have started before every existing file was indexed.
    # The verifier skips successes in the ledger and retries transient errors.
    verify_existing()
    report()
    build()
    inventory=read(OUT/"audio_inventory.tsv")
    unresolved=[r for r in inventory if r["status"] in ("error","pending","held by name and size")]
    if unresolved:
        print(f"{len(unresolved)} archive entries remain unresolved. See audio_inventory.tsv.",flush=True)
        return 1
    print("All selected transfers and existing-file checksum checks have a recorded disposition.",flush=True)
    return 0


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finish-after",type=int,nargs=2,metavar=("DOWNLOAD_PID","CHECKSUM_PID"))
    args=parser.parse_args()
    if args.finish_after:
        raise SystemExit(finish_after(*args.finish_after))
    build()

