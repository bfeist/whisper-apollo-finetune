# Fine-tuning distil-large-v3.5 on Apollo mission audio

## Abstract

The goal is to transcribe the Apollo 30-track Mission Control audio archive as accurately as possible without routine manual transcription or correction. The archive has no comprehensive human-written transcript. This repository prepares candidate examples for fine-tuning **distil-large-v3.5** by pairing a separate collection of Apollo space-to-ground recordings with the original typewritten transcripts of those calls.

Whisper transcribes the space-to-ground audio. Mission time and shared words link each segment to a historical line. Exact matches and segments with one, two, or three disputed words enter the same selection process. A text-only model can choose the historical word, retain the Whisper word, or abstain at each disputed position. After clip checks, holdouts, and deduplication, **31,575 candidate clips span 27.593 hours**. All are machine proposals pending human review. **Zero labels are approved for training.** Fine-tuning and evaluation against the stock model are planned.

## 1. Motivation

The 30-track recordings preserve conversations among flight controllers on internal voice loops. This archive is much larger than the collection of spacecraft-to-ground calls used here. The typewritten transcripts of those calls provide examples of mission vocabulary, including callsigns, instrument names, and numerical readbacks. The planned experiment will test whether learning from those examples improves recognition of controllers speaking on the loops. A spacecraft call can also be heard on a controller loop as a rebroadcast. Evaluation must distinguish those calls from controller speech and keep all copies of an exchange in the same split. [Apollo 15 restoration project](https://github.com/bfeist/Apollo_15) · [Kaushik et al., Interspeech 2017](https://www.isca-archive.org/interspeech_2017/kaushik17_interspeech.pdf)

The space-to-ground recordings come from Apollo audio collections at the Internet Archive and the U.S. National Archives. Technical air-to-ground transcripts, mission utterance tables, and timed speech in NASA’s flight and surface journals offer a second reading of a call, often with a speaker and Ground Elapsed Time (GET). A printed edition may omit a turn, a journal may include editorial commentary, and two editions may disagree. We use spoken passages to propose specific corrections. Agreement between texts alone cannot determine what was audible. [NASA Apollo Lunar Surface Journal and Apollo Flight Journal](https://www.nasa.gov/history/alsj-and-afj/)

## 2. Methods

### Linking a recorded call to its historical wording

The recognizer uses English distil-large-v3.5 with beam size 1, batch size 16, and FP16 inference. A wav2vec CTC aligner assigns times to its words. Where the reel clock and mission clock differ, recognizable phrases at known mission times provide local anchors. The matcher searches near the inferred GET for a historical line that shares words with the **complete Whisper segment**. A unique contiguous excerpt of a longer line can qualify. Competing matches, uncertain clock estimates, and flagged word timings can each disqualify a segment. [Source processing](run_sg.py) · [Tape clock](tape_clock.py) · [Reference matching](build_dataset.py)

![Mission audio supplies Whisper words and wav2vec timings. Mission time and shared words identify a historical transcript line. Exact agreement bypasses GLM. An eligible disagreement offers GLM one historical word to choose or decline.](docs/figures/figure01_pipeline.png)

**Figure 1. How a historical transcript supplies a correction.** In the invented excerpt, Whisper reads “check” and the transcript reads “test.” Code proposes that specific substitution. GLM 5.3 Flash reads the segment, historical reading, proposed change, speaker, and neighboring Whisper text. It receives no audio. If the texts already agree, the segment goes directly to clip and split checks before human review. [Vector figure](docs/figures/figure01_pipeline.svg)

### Resolving disagreements without changing the recording

For a single disputed word, the matcher requires at least five comparable words in the segment. For two or three, it requires a unique time-matched line, at least five unchanged words, and disagreements at no more than 30% of positions. Each proposed change must map to an aligned, unflagged word. Rules screen numerical and sensitive wording changes. The model is instructed to abstain on uncertain callsigns, negations, and readbacks. [Decision rules and model prompt](hgx_edits.py) · [One-word replay checks](sg_hgx.py) · [GLM 5.3 Flash model card](https://huggingface.co/zai-org/GLM-5.3-Flash)

![One, two, or three disputed words receive fixed replace, keep, or abstain decisions. An abstention withholds the clip. Eligible wording goes into one human review queue.](docs/figures/figure02_hgx_decisions.png)

**Figure 2. Proposed and applied substitutions.** GLM sees the original segment, neighboring Whisper text, the historical reading, and specific word pairs. If it replaces one word and keeps two, the clip has three proposed substitutions and one applied substitution. Any abstention withholds the whole clip. Exact matches need no GLM decision. The model cannot insert words, delete words, or change word boundaries. [Vector figure](docs/figures/figure02_hgx_decisions.svg)

### Defining the clip and protecting the splits

A clip is identified by its source checksum, channel or mix, native sample rate, and half-open frame interval. The builder cuts from the first to the last aligned word with up to 200 ms of padding on either side, respects adjacent segments, and accepts clips from 0.35 to 30 seconds. The loader resamples the interval to 16 kHz mono. The candidate record retains the original Whisper text and the wording proposed for review. [Clip builder](build_dataset.py) · [Audio loader](training_data.py)

Apollo 15 reserves GET hours 104–120 for validation and 144–160 for test, with three-minute guards. The review dataset excludes the shared mission-time blocks, reserved review examples and their neighborhoods, duplicate mission events, and overlapping source frames. It also reserves the Apollo 13 flight-director interval GET 055:46:46–062:06:54 with a three-minute guard. These rules catch known copies of an exchange. Alternate restorations and rebroadcasts still require an audit before evaluation. [Mission and review reservations](build_flight_training.py)

## 3. Corpus results

**Table 1. Recording coverage and review candidates.** Recording-hours include silence, overlap, and repeated transmissions. Candidate hours sum the duration of the selected clip intervals, including padding. The duration of distinct, intelligible speech across the archive has not been independently measured.

| Quantity | Observation | Scope |
|---|---:|---|
| Catalog inventory | 793 recordings · 1,948.00 raw hours | Durations from catalog frame counts and rates |
| Verified source audio | 793 recordings · 1,944.70 hours | Decoded frame counts for 34 MP3s explain the difference |
| Recognized segments examined | 441,619 | 12,062 chunks from the 793 catalog recordings |
| Recordings considered | 810 | Catalog plus 17 Apollo 15 recordings from the U.S. National Archives |
| Unified review dataset | **31,575 clips · 27.593 candidate hours** | One clip per mission event after checks and reservations |
| Training-approved labels | **0** | Human review and training approval are outstanding |

![Candidate audio duration and clip counts by Apollo mission. Apollo 17 contributes 7,060 clips and 6.050 hours. No Apollo 7 clips passed selection.](docs/figures/figure03_accepted_hours.png)

**Figure 3. Space-to-ground clips available for review.** The bars show candidate audio duration for each mission. A mission with zero selected clips can still contain speech. [Vector figure](docs/figures/figure03_accepted_hours.svg)

**Table 2. Proposed versus applied word substitutions among all 31,575 candidates.** Rows count positions at which the historical wording differed from Whisper. Columns count words the machine actually changed. A keep preserves the Whisper word. Punctuation and capitalization do not count as substitutions.

| Proposed per clip | 0 applied | 1 applied | 2 applied | 3 applied | Clips |
|---|---:|---:|---:|---:|---:|
| 0 (matching words) | 25,288 | 0 | 0 | 0 | 25,288 |
| 1 | 82 | 4,100 | 0 | 0 | 4,182 |
| 2 | 440 | 271 | 888 | 0 | 1,599 |
| 3 | 149 | 57 | 51 | 249 | 506 |
| **All candidates** | **25,959** | **4,428** | **939** | **249** | **31,575** |

The candidate selection reconciled 35,827 input records. These comprised 29,470 previously selected exact-match or single-disagreement records and 6,357 segments investigated for two or three disagreements. Of those 6,357, 2,105 qualified. The remaining 4,252 each have one recorded exclusion reason. Of these, 1,181 contained an abstention, 8 failed clip timing or boundary checks, 1,359 fell outside the allowed flight window or within a reservation, and 1,704 repeated a mission event already represented. Among the 82 single-disagreement keeps, 23 have no matching historical edition recorded. Listening is needed to establish the wording in every group.

### Tape-clock agreement with historical timestamps

![Apollo 11 reel 173-AAA. Matched phrases pair tape time with historical transcript time. The upper plot shows the validated clock, and the lower plot shows its errors on held-out matches.](docs/figures/figure04_timing_curve.png)

**Figure 4. Mapping Apollo 11 reel 173-AAA to Ground Elapsed Time.** This recording contains commentary and space-to-ground calls. A six-word sequence near the start of a Whisper segment at tape time **00:24:10.51** identifies line 8,408 of the historical mission transcript, stamped **GET 102:35:47**. Each such match supplies a pair of times. The clock groups fitting pairs in two-minute bins and interpolates their median offsets within validated spans. The circled pair was held out. The curve predicted **GET 102:35:47.72**, 0.72 seconds later than the transcript stamp. [Vector figure](docs/figures/figure04_timing_curve.svg) · [Figure generator](docs/draw_timing_curve.py)

The reel yielded 162 unique phrase matches. Of these, 120 fitted the clock, 21 were reserved for validation, and 21 were held out for testing. Nearby anchors supplied estimates for 15 of the 21 test matches. Using the curve when that lookup had no estimate increased coverage to 17 of 21. Both additional estimates were within 0.72 seconds of their transcript stamps. Across the catalog, 239 reels had a validated curve span. Of 5,931 held-out matches, nearby anchors alone covered 4,359 and the combined method covered 4,509. Of the 150 additional predictions, 146 were within ten seconds. This test measures agreement with historical timestamps on recognizable phrases. It leaves clock accuracy in long stretches without anchors unresolved.

## 4. Planned recognition experiment and limitations

After human review and approval, fine-tune **distil-whisper/distil-large-v3.5** on the approved examples. The primary comparison is the stock distil-large-v3.5 checkpoint. Stock Whisper large-v3 is an optional **evaluation-only** comparison. Freeze the evaluation recordings, references, text normalization, and decoding settings before testing. Choose the adapted checkpoint on validation audio. To isolate the value of the historical corrections, a second distil-large-v3.5 training condition could use the original Whisper words on exactly the same intervals. [Distil-large-v3.5 model card](https://huggingface.co/distil-whisper/distil-large-v3.5) · [Whisper large-v3 model card](https://huggingface.co/openai/whisper-large-v3)

The fixed Apollo 15 split supplies 272 validation clips (0.187 hours) and 606 test clips (0.419 hours) for independent reference preparation. Its validation and test intervals are reserved from the candidate dataset. Assisted review shows the proposed text immediately so a reviewer can listen, correct the wording, or flag bad audio quickly. The unified queue can be filtered by the number of applied substitutions. Saving a listening judgment records review evidence. Training approval is a separate step. Model scoring needs references prepared independently from the recordings, including for the 5 validation and 14 test labels that retained Whisper wording without a matching edition.

Report paired word error rates and uncertainty by recording or mission-time block. Count number and callsign errors separately. Because transcript matching favors speech the stock recognizer already handles, also evaluate continuous held-out audio for missed turns and words emitted in silence. On Mission Control loops, distinguish a controller speaking in the foreground from a rebroadcast spacecraft call. The corpus yield and clock measurements above establish neither a recognition gain nor transfer to controller speech.

## 5. Reproducibility

The published repository includes source for recognition, historical matching, timing, and clip selection. The audio, reference snapshots, decision receipts, local review application for the unified dataset, and candidate records are held separately. Reconstructing the dataset requires the same frozen inputs and review reservations.

Each candidate retains its source checksum and native frame interval, original Whisper text, proposed wording, mission event, and proposed and applied edit counts. Records with word decisions retain their decision identifiers. The build checks the input manifest digests, replays the saved multiword decisions, and reconciles event IDs and overlapping intervals. A separate exclusion ledger identifies withheld records. The canonical candidate manifest has SHA-256 `d7c071114f178f85bbcea13792ace0ec27f2b0a20cf53c82c18a7efc8917ae78`. Its rows are pending review and the local training loader requires explicit human approval. Structural verification and sample audio playback do not measure acoustic correctness.
