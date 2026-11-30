# Whisper and HGX for the crewed Apollo missions

The [production catalog](../inputs/sg_runs/sources.tsv) covers 793 recordings across Apollo 7–17, approximately 1,948 recording hours. It combines the reconstruction selections with playable releases from the [audited archive inventory](../inputs/source_material/audio_inventory.tsv) and the longer Apollo 17 transfers. The 17 existing Apollo 15 NARA timing products enter the review and training export through their own verification report, bringing the review library to 810 recordings. Source recordings stay on the share.

```powershell
..\Apollo_15\.venv\Scripts\python.exe -Bu scripts/prepare_flight_references.py
..\Apollo_15\.venv\Scripts\python.exe -Bu scripts/prepare_sg_sources.py
..\Apollo_15\.venv\Scripts\python.exe -Bu scripts/run_flight_corpus.py
```

The first two commands prepare timed historical readings and inventory the recordings available for matching. The third resumes Whisper and HGX, verifies the corrected words against the original word timings and builds the source-linked training manifest. The audio catalog includes whole reels for clock fitting. Dataset coverage consists of individual matched utterances. Follow `runs/sg/flight-whisper.log` and `runs/sg/flight-hgx.log` during a run.

Start `uv run python -Bu scripts/review/review_transcripts.py` and open [Mission recordings](http://127.0.0.1:8765/recordings). Search all published transcripts together or narrow by mission, recording and HGX decision. Open a result to hear the original audio and review its wording. Queued recordings appear in the same selector. The server picks up new publications automatically. A listening correction saved from the recording browser is a hand-picked review. The answer-key quality estimate uses random draws.

For plain full-text search of the corrected transcripts across all 810 recordings, run `uv run python -B scripts/search_transcripts.py serve` and open http://127.0.0.1:8770/. The first start builds `runs/sg/transcripts.sqlite3` (about 20 seconds). Run `uv run python -B scripts/search_transcripts.py index` to pick up new publications. Each hit shows the recording file with its cue time and the mission GET where one is known. A GET marked `~` was estimated from the tape clock. Hits play from the share through FFmpeg.

The supervisor publishes a training export once each mission has a corrected recording, again after each 50 additional publications and after final verification. You can also run `scripts/build_flight_training.py` between these checkpoints. The [build report](../dataset/historical/report.json) gives publication counts, clip counts and hours by mission. The combined manifest draws from the existing Apollo 15 training split and eligible, reference-supported Whisper segments. It reserves the validation and test intervals, Apollo 13 flight-director evaluation, saved listening reviews and the current per-mission answer-key sample. A mission with few accepted clips can initially have its entire sample reserved for review. These evaluation reservations apply automatically when the export is built.

## Original reconstruction selections

The initial four-mission catalog queued 214 recordings. The [runner](../scripts/run_sg.py) uses the Apollo 15 Python environment and calls its existing batched faster-whisper recognizer, speech detector, CTC word aligner and resumable chunk store. Results are under [runs/sg](../runs/sg).

| Mission | Queued sources | Approximate source hours | Selection |
|---|---:|---:|---|
| 11 | 37 | 104.51 | Mission commentary reels 155–188, plus 313-AAA, 938-AAG and 550-AAG. The last includes Flight Director and spacecraft speech. Uses 32 WAVs and five MP3s where the corresponding WAV was absent in the mission audio directory. |
| 13 | 50 | 304.90 | Tracks 3 and 5 from the historical seven-track reels 405–429, as used in the Premiere reconstruction, plus the combined Flight Director and air-to-ground reel 795-AAB. The restored subfolders include some files marked `orig`. Reel 428 track 5 is a zero-byte original with no restored copy. Reel 427 track 3 ends after approximately two hours. |
| 15 | 60 | 177.30 | Internet Archive reels 540–601. 550-AAG is left out because it is a byte copy of the Apollo 11 release. 595 and 598 are left out because their decoded audio matches 594 and 597. The stereo 590–592 transfers are used and the mono copies under `alternates/` are skipped. Reels 599–601 are mostly recovery audio; only clips matched to technical air-to-ground rows reach the review. The NARA flight tapes run separately (below). |
| 17 | 67 | 200.84 | Mission commentary and technical air-to-ground reels from the reconstruction's Internet Archive directory. The copies found there are MP3s. Reel 793 is absent, as the [mission notes](<../../Apollo17.org/MISSION_DATA/A17 master TEC and PAO notes.txt>) record. The catalog keeps the separately named prelaunch 765 and technical 772 files, and selects the `_unreversed` files used in the Premiere project for 796 and 803. |

These are recording hours, including quiet periods and PAO. Each cataloged recording has its own source identity and file clock.

## Operation

The full run checks a nominal ten-minute chunk from each selected mission, including both reconstruction tracks from Apollo 13 reel 410. It then processes a flight-dialogue reel from each newly added mission and interleaves the remaining missions in groups of six sources. GPU jobs share the recognizer and aligner within one process. The Apollo 15 defaults select English `distil-large-v3.5`, batch 16, beam 1, CUDA FP16 and speech detection at 0.12. Its CTC pass aligns the recognized words to the source recording. Each batch checks the stored receipts and retries incomplete chunks once. Rerunning checks prior work and computes the outstanding chunks.

From PowerShell in this project:

```powershell
uv run python -B scripts/run_sg.py status
Get-Content runs/sg/queue.log -Tail 15
Get-Content runs/sg/queue.err -Tail 10
```

To request a graceful stop or resume in the foreground:

```powershell
uv run python -B scripts/run_sg.py stop
# After the queue exits, start or resume.
..\Apollo_15\.venv\Scripts\python.exe -Bu scripts/run_sg.py run
```

For a single mission append `--mission 13`. To run just the initial checks append `--pilot-only`. The queue lock prevents a second instance from sharing the store. Session receipts and failure logs are under [evidence](../runs/sg/evidence). The initial detached process redirects stdout and stderr to `queue.log` and `queue.err`. A foreground invocation prints to the console.

To regenerate the catalog after a source is restored or changed, run `uv run python -B scripts/prepare_sg_sources.py`. The catalog builder reads the audited holdings and applies the four established reconstruction selectors. The runner, HGX worker and review take their mission lists from the catalog. Both preparation and transcription accept `--share` for an alternate mount of the same archive. The runner hashes every selected input and checks its format. For MP3s it measures the decoded frame count using FFmpeg, caches it by content hash and uses Apollo 15's FFmpeg sample-range reader. WAV reads use the native PCM sample clock.

## From the runs to training labels

Open `timings/<settings-id>/sources/sg<mission>/<reel-or-track>/<identity>/chunks/cNNNNN/segments.jsonl.gz` under [the run directory](../runs/sg). Source metadata and chunk receipts preserve the original path, sample rate, source hash and recognition settings. Each aligned word's `sf` and `ef` are frame offsets on that recording. Dividing by the source sample rate gives elapsed **file time**. The [catalog](../inputs/sg_runs/sources.tsv) retains JSC clock fields as source strings. Their formats and accuracy vary. For Apollo 13 it also links [available restoration markers](../inputs/13/reel_markers) with local time and mission GET.

On the initial run, four chunks yielded **1,616 words** with zero failed CTC contexts. As a separate content check, six-word sequences found in the recognition matched unique times in the historical tables. Apollo 11 reel 938-AAG matched GET 109:13:24, Apollo 13 reel 410 matched 028:53:25 on both tracks, and Apollo 17 reel 771 matched 021:39:55. This establishes source and transcript correspondence at those points. It does not calibrate a whole reel or verify every recognized word.

For each new reel, fit the file-to-GET relationship at multiple distinctive calls, check splices and drift, then use the [training-data method](TRAINING_DATA.md) to link the recorded exchange to the corresponding passage. Preserve the mission, source identity and raw recognized words. Keep PAO and Flight Director entries identifiable and reserve the Apollo 13 flight-director evaluation interval across any feeds covering that interval. If an Apollo 15 tape is confirmed in both the Internet Archive and NARA collections, exclude the redundant tape before selecting clips.

## HGX word correction

Run the worker alongside Whisper. Once a recording has complete chunk receipts, it matches against timed dialogue in `inputs/<mission>/historical_readings.tsv`. Each row links to an archived journal chapter or an original transcript PDF. The HGX endpoint receives the proposed word change, historical reading and neighboring utterances. New results go under `runs/sg/hgx-historical`. Older mission masters and saved listening choices can identify recordings for investigation. An exchange needs a historical source to enter training. The resolved Whisper wording can differ from that source.

```powershell
..\Apollo_15\.venv\Scripts\python.exe -Bu scripts/sg_hgx.py --workers 3
```

The matcher locates distinctive six-word phrases and requires two nearby, independent references whose clock offsets agree within nine seconds. It can find a phrase within or across adjacent rows and send HGX the surrounding historical lines. Exact normalized matches are recorded locally. HGX reviews single-word substitutions with at least four other matching words and a usable word timestamp. Edits involving flagged timings, numbers or negations are withheld. Each HGX decision is checkpointed so an interrupted run can resume.

### Playback drift

Whisper timestamps and clip boundaries use the tape's native sample clock. The corrected transcript uses mission elapsed time (GET). Each recording has its own `clock.json` beside the corrected segments, including separate maps for alternate tracks. Each knot stores file seconds and the offset to add to those seconds to obtain GET. Linear interpolation between knots allows the offset to grow or shrink during playback. The existing Apollo 15 dataset uses its own [fitted reel clocks](../inputs/15/sg/sg_drift_maps.json).

For Internet Archive recordings the matcher first uses the original nearby pair of distinctive calls. When that pair is unavailable it consults the tape's curve. The curve uses unique transcript-line anchors, groups offsets into two-minute bins and takes the median tape time and offset in each bin. It splits at gaps over ten minutes and at adjacent offset changes larger than six seconds plus 2.5% of the elapsed interval. A piece needs at least five fitting anchors and three separate validation calls inside its knot range, all within ten seconds. Prediction ends at the outer knots. A segment recovered this way records its predicted mission time in `clock_get`; the matched transcript line has its own GET in `review.get`.

Transcript line number modulo eight assigns six folds to fitting, one to span validation and one to testing. Of 2,196 held-out tape/line observations, the original lookup predicted 1,729 and the combined lookup predicted 1,803. All 74 additional predictions landed within ten seconds of the transcript time. This measures timing on recognizable calls. It does not measure the correctness of HGX wording or performance during long stretches without anchors.

Across 154 recordings, 79 supported at least one validated curve span. The new run recovered time estimates for 2,875 segments, including 225 additional exact transcript matches and 50 additional HGX replacements. For example, Apollo 17 reel 766 gained 56.6 seconds of offset between tape times 00:24:02 and 01:36:04. Per-tape files retain the knots, accepted and rejected pieces, validation errors and held-out results. The [original run](../runs/sg/hgx/verification.json) remains available for comparison.

The [progress summary](../runs/sg/hgx-historical/summary.json) counts the recordings and decisions. In `runs/sg/hgx-historical/<mission>/<reel>/<identity>/segments.jsonl.gz`, each segment carries a review status. An accepted replacement changes the disputed word in the segment text and word list. Each reference-supported match includes the mission transcript's line number and GET in seconds. Unmatched or uncertain segments retain the raw recognition. Clock agreement and text matches alone do not establish accuracy against the audio.

After both queues finish, run the audit. It compares every output word and frame boundary against the original Whisper segment, replays each accepted edit and checks its saved HGX decision. It writes recording, segment, word and decision counts per mission under `runs/sg/hgx-historical/verification.json`. The export then applies the full-passage, clip and split checks.

```powershell
..\Apollo_15\.venv\Scripts\python.exe -Bu scripts/sg_hgx.py --verify
```

## Apollo 15 NARA

Apollo 15 has 60 selected Internet Archive reels and 17 NARA flight tapes in the space-to-ground corpus. The NARA collection adds roughly 109 recording hours. Sixteen tapes use the existing mono mixes rendered at mission rate from IRIG-B. The mix WAVs and their Whisper and CTC receipts stay in the Apollo 15 data directory. Reel 653-AAA uses original track 3 because the tape has too little timecode for a respeed map. The original tracks share audible programme, and spot measurements found track 3 had stronger speech relative to its noise floor in the last sampled window. Its GET estimate uses distinctive phrases in the transcript.

```powershell
..\Apollo_15\.venv\Scripts\python.exe -Bu scripts/run_nara_653.py
..\Apollo_15\.venv\Scripts\python.exe -Bu scripts/nara_hgx.py
```

The second command checks the respeed provenance against the Whisper source identity and applies the measured voice-row offsets where available. It searches for a unique spoken passage in the indexed journals and transcript PDFs around the mapped GET. HGX can adjudicate one proposed word replacement at a time. New replay audits write per-reel results to `runs/sg/hgx-historical-nara/verification.json`. The [earlier NARA verification report](../runs/sg/hgx-nara/verification.json) records the original run. The available technical transcript contains no usable timed events in the range covered by 655-AAA, so its recognition is available for review without automatic training labels.

## Optional listening evaluation

```powershell
uv run python -Bu scripts/review/review_transcripts.py
```

The review builds a **human-verified answer key** and measures whether the automatic labels are good enough to train on. The page draws up to **100 accepted clips per mission** as recordings become available. Earlier reviews count toward it. Use `--target` to change the sample size and `--missions 11,17` to restrict the missions. Apollo 15 includes both its Internet Archive reels and the NARA tapes. The page header shows overall and per-mission progress, verified speech time and estimated time remaining. [Apollo Answer Key](http://127.0.0.1:8765/)

Each clip plays automatically. The text box is prefilled with the automatic label. When the label differs from Whisper's wording, both readings are shown with the differences highlighted, and **Use this** copies one into the box. Correct the words, false starts and repeats you hear, then press **Enter**. Standalone “um”, “uh” and “ah” are optional. Keep meaningful replies such as “uh-huh”. **Can't use this clip** records a cut-off start or end, overlapping speakers, unclear audio or a wrong clip, and removes that clip from the answer key. Older "neither correct" reviews come first as **old notes to finish** so their notes can become transcripts. Recently saved clips can be reopened and edited. Keyboard: `Ctrl+Space` plays or pauses, `Esc` replays and `Shift+Enter` skips for this session. **With context** adds up to two seconds on either side, and **Slow** plays at 0.75× speed.

The quality panel compares the verified text with the automatic labels using lowercase words without punctuation. Both exact agreement and word error rate ignore standalone hesitation sounds on either side. The export retains the transcript as saved. It reports the share of sampled clips whose label was exactly right, with a 95% Wilson interval, against the proposed 95% pilot gate. An unusable clip counts as a label failure. It also reports word error rates for the automatic labels and for stock Whisper on the verified clips. A fine-tuned model needs to beat both on this audio. Reviews first saved in the earlier per-reel diagnostic queue count toward progress and the answer key but are left out of the gate estimate, because that sampler over-represented HGX decisions. The same transmission often appears on more than one recording: Apollo 13's tracks 3 and 5, overlapping reels, and Apollo 15 transmissions on both the Internet Archive and NARA. Candidates matched to the same transcript line whose recognized words mostly agree count as one transmission. The sample and the export keep one copy: an already reviewed clip, then the NARA copy, then the first in sample order.

Reviews are saved in `runs/sg/listening_reviews.sqlite3`, keyed to the transcript version that was reviewed. **Download verified clips** exports the confirmed and corrected clips as a manifest in the `training_data.ApolloDataset` format. It includes `text` (the human transcript), `machine_text`, `asr_text`, the source frame range and `label_method` (`human_verified` or `human_corrected`). Use it as held-out test data. Keep these clips, and any other copy of the same exchanges, out of training. **Raw review log** downloads every saved review with its evidence.

### Separate clip audio from wording

Use **Clip audio** to record a cut-off start/end, unwanted audio at either edge, overlap, or another audio problem. If the words are still clear, save the transcript and the flag together. Use **Can't use this clip** when no reliable transcript can be saved. Audio flags are reported separately, and those ranges are left out of the verified-clip download. Older saved transcripts retain their original export eligibility, but are treated as not assessed for the new clean-cut wording score. Their historical exact-match count appears separately.

Run the feedback diagnostic to decide what to change next. It reads the review database without editing it or restarting a run. It compares stock Whisper, the automatic label and the saved transcription, routing confirmed cuts to segmentation, uncertain edge-only differences to listening, and likely wording regressions to HGX or candidate rules. Use the optional text-only HGX analysis for suggested changes and a validation plan, then test those changes on a separate cohort before deploying.

    uv run python -B scripts/review/review_hgx_diagnostics.py
    uv run python -B scripts/review/review_hgx_diagnostics.py --limit 24 --send

The second command sends selected transcript excerpts and structured audio reasons to configured HGX, not audio or free-form notes. It does not apply recommendations or write training labels.

### Use feedback in an HGX pilot

Use the exported rows to identify recurring errors. Wording and abstention patterns can inform the prompt. Cut boundaries and wrong reference matches belong in the clipping and matching code. Write the revised instructions in a UTF-8 file such as `review-prompt.txt` and replay the affected reel keys from [the source catalog](../inputs/sg_runs/sources.tsv):

```powershell
..\Apollo_15\.venv\Scripts\python.exe -Bu scripts/sg_hgx.py --pilot-reel sg17/771-AAA --prompt-addendum review-prompt.txt --pilot-output runs/sg/hgx-pilots/wording
uv run python -Bu scripts/review/review_transcripts.py --port 8767 --hgx-dir runs/sg/hgx-pilots/wording --missions 17 --database runs/sg/hgx-pilots/wording/reviews.sqlite3
```

Open the pilot at [port 8767](http://127.0.0.1:8767/). The pilot directory contains only the replayed reel, so the sample comes from that reel. Its separate database keeps pilot reviews out of the main answer key. The pilot keeps the published run intact and verifies each replay against Whisper. It sends the new instructions and the normal candidate text to the configured HGX endpoint. The local review server and JSONL export make no HGX requests.

### Second review of HGX keeps

Use `--recheck-keeps` to replay published first-pass decisions into a pilot directory. HGX reconsiders each keep. When it proposes a replacement, a second request sees the target with the disputed word masked and only the neighboring ASR for context. The pilot applies the replacement when the predicted word matches the original bounded proposal. Each decision links to its first-pass receipt and records the second choice and any masked-word prediction. The reel audit checks the resulting word edits and frame boundaries.

```powershell
..\Apollo_15\.venv\Scripts\python.exe -Bu scripts/sg_hgx.py --recheck-keeps --pilot-reel sg11/183-AAA --pilot-output runs/sg/hgx-pilots/listening-250/replay
```

The pilot used the first 250 reviews for development. The last 50 contained four first-pass keeps. All four matched the listening answers in both runs. Across eight reels the pilot proposed 16 replacements and 10 abstentions. The listening list includes 22 fresh changes with audio links. [Paired results](../runs/sg/hgx-pilots/listening-250/comparison.json) · [Listening list](../runs/sg/hgx-pilots/listening-250/audit.md)

### Replay the Listen wording experiment

The November 29 pilot tested what happens when HGX sees stronger instructions about spoken names, abbreviations and shifted words. For example, the reference for “mapping camera on” read “the Mapping Camera.” Applying three positional substitutions would assign two words to different audio intervals. The optional candidate filter withholds a segment when a replacement moves a shared word within a contiguous group of disputed slots, or when two disputed slots map to joined printed initials such as “G&N.” It preserves all-keep decisions. [Listen and alignment findings](../runs/sg/hgx-pilots/listen-502/findings.md)

Of 55 clean multiword listening reviews, 44 published labels matched the listener. The filter retained 43 exact labels among 51 retained clips. Adding the revised HGX prompt yielded 22 exact labels among 33 retained clips. The production pipeline keeps the existing HGX prompt. The separate pilot candidate build records its original filter decisions in `dataset/candidates-slot-check`. [Reviewed decisions](../runs/sg/hgx-pilots/listen-slot-check/multiword/fe74fa0ba1a6cf8bdf8039473b3c7d083c0c446324241fcbd5122274bf9f9a01/comparison.json) · [Pilot filter impact](../runs/sg/hgx-pilots/listen-slot-check/candidate-impact.json)

The normal candidate build and historical training export check for crossed words and joined initials within consecutive slots that HGX actually replaced. An unchanged word ends the run. This preserves decisions in which only one word changed and permits HGX to keep all the original words. On the previously published historical training manifest the production rule flagged 95 shifts and four joined initials among 1,643 machine multiword labels. The four excluded examples in the listening sample included one listener-confirmed transcript: HGX placed “Fred” in the previous timed slot. A clean human review can still supply the training transcript for that clip. [Production rule, examples and measured impact](../runs/sg/hgx-pilots/listen-slot-check/production-policy-impact.json)

```powershell
uv run python -B scripts/build_candidates.py --withhold-slot-conflicts
uv run python -B scripts/build_candidates.py --withhold-slot-conflicts --verify
uv run python -B scripts/review/replay_listen_hgx.py --through 2026-11-29T23:20:37.804603+00:00
```

The last command replays the revised prompt against the frozen multiword proposals for clean, transcribed Listen rows. Local scoring compares each result to the saved words. Only the original ASR, historical passage, neighboring ASR and proposed word pairs go to HGX. Use `--after` with the earlier cutoff to score later reviews. For a single-word reel, pass `docs/listen-hgx-addendum.txt` to the existing `sg_hgx.py --pilot-reel` workflow.
