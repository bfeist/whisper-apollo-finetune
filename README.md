# Fine-tuning distil-large-v3.5 on Apollo mission audio

## Abstract

The goal is to transcribe the Apollo 30-track Mission Control audio archive as accurately as possible without routine manual transcription or correction. The archive has no comprehensive human-written transcript. This repository prepares candidate examples for fine-tuning **distil-large-v3.5** by pairing a separate collection of Apollo space-to-ground recordings with the original typewritten transcripts of those calls.

The available historical transcripts determine which parts of each recording can enter fine-tuning. An eligible clip has a corresponding spoken passage in the Apollo Flight Journal, Lunar Surface Journal or an original transcript PDF. Whisper supplies the words and wav2vec aligns them to source frames. The text-only correction worker (HGX in the code) adjudicates disputed words. Exact agreements pass directly to clip checks. The source requirement applies to the recorded exchange. The training builder checks the aligned boundaries and applies listener-approved timing repairs. HGX can use the preceding and following transcript lines and retain a spoken word that differs from the historical wording. Gaps, ambiguous matches and unresolved wording are excluded automatically. Training requires no listening pass.

The current training, validation and test manifests are under `dataset/historical/`. Each row identifies the source passage, document checksum, original Whisper text and audio interval. The training experiment is still planned. [Build report](dataset/historical/report.json) · [Loading and rebuilding the data](docs/TRAINING_DATA.md)

## 1. Motivation

The 30-track recordings preserve conversations among flight controllers on internal voice loops. This archive is much larger than the collection of spacecraft-to-ground calls used here. The typewritten transcripts of those calls provide examples of mission vocabulary, including callsigns, instrument names, and numerical readbacks. The planned experiment will test whether learning from those examples improves recognition of controllers speaking on the loops. A spacecraft call can also be heard on a controller loop as a rebroadcast. Evaluation must distinguish those calls from controller speech and keep all copies of an exchange in the same split. [Apollo 15 restoration project](https://github.com/bfeist/Apollo_15) · [Kaushik et al., Interspeech 2017](https://www.isca-archive.org/interspeech_2017/kaushik17_interspeech.pdf)

The space-to-ground recordings come from Apollo audio collections at the Internet Archive and the U.S. National Archives. Technical air-to-ground transcripts, mission utterance tables, and timed speech in NASA’s flight and surface journals offer a second reading of a call, often with a speaker and Ground Elapsed Time (GET). A printed edition may omit a turn, a journal may include editorial commentary, and two editions may disagree. We use spoken passages to propose specific corrections. Agreement between texts alone cannot determine what was audible. [NASA Apollo Lunar Surface Journal and Apollo Flight Journal](https://www.nasa.gov/history/alsj-and-afj/)

## 2. Methods

### Linking a recorded call to its historical wording

The recognizer uses English distil-large-v3.5 with beam size 1, batch size 16, and FP16 inference. A wav2vec CTC aligner assigns times to its words. Where the reel clock and mission clock differ, recognizable phrases at known mission times provide local anchors. The matcher searches the nearby transcript in source order. A clip can begin or end inside a line, span neighboring lines, or share a typed line with another clip covering different words. Competing matches, uncertain clock estimates, and flagged word timings can each disqualify a segment. [Source processing](scripts/run_sg.py) · [Tape clock](scripts/tape_clock.py) · [Reference matching](scripts/build_dataset.py)

![Mission audio supplies Whisper words and wav2vec timings. Mission time and shared words identify a historical transcript line. Exact agreement bypasses GLM. An eligible disagreement offers GLM one historical word to choose or decline.](docs/figures/figure01_pipeline.png)

**Figure 1. How a historical transcript supplies a correction.** In the invented excerpt, Whisper reads “check” and the transcript reads “test.” Code proposes that specific substitution. GLM 5.3 Flash reads the segment, historical reading, proposed change, speaker, and neighboring Whisper text. It receives no audio. If the texts already agree, the segment goes directly to clip and split checks before export. [Vector figure](docs/figures/figure01_pipeline.svg)

### Resolving disagreements without changing the recording

For a single disputed word, the matcher requires at least five comparable words in the segment. For two or three, it requires a unique time-matched line, at least five unchanged words, and disagreements at no more than 30% of positions. Each proposed change must map to an aligned, unflagged word. Rules screen numerical and sensitive wording changes. The model is instructed to abstain on uncertain callsigns, negations, and readbacks. [Decision rules and model prompt](scripts/hgx_edits.py) · [One-word replay checks](scripts/sg_hgx.py) · [GLM 5.3 Flash model card](https://huggingface.co/zai-org/GLM-5.3-Flash)

![One, two, or three disputed words receive fixed replace, keep, or abstain decisions. An abstention withholds the clip. Eligible wording goes into one human review queue.](docs/figures/figure02_hgx_decisions.png)

**Figure 2. Proposed and applied substitutions.** GLM sees the original segment, neighboring Whisper text, the historical reading, and specific word pairs. If it replaces one word and keeps two, the clip has three proposed substitutions and one applied substitution. Any abstention withholds the whole clip. Exact matches need no GLM decision. The model cannot insert words, delete words, or change word boundaries. [Vector figure](docs/figures/figure02_hgx_decisions.svg)

### Defining the clip and protecting the splits

A clip is identified by its source checksum, channel or mix, native sample rate, and half-open frame interval. The builder cuts from the first to the last aligned word with up to 200 ms of padding on either side, respects adjacent segments, and accepts clips from 0.35 to 30 seconds. The historical training export also withholds machine labels whose dominant internal gap straddles discarded audio. A listener-approved recut records the original interval and the replacement bounds. The loader resamples the interval to 16 kHz mono. The candidate record retains the original Whisper text and the wording proposed for review. [Clip builder](scripts/build_dataset.py) · [Audio loader](scripts/training_data.py)

On every mission, GET hours 104–120 supply validation clips and 144–160 supply test clips, with three-minute guards. The review dataset excludes the shared mission-time blocks, duplicate mission events, and overlapping source frames. It also reserves the Apollo 13 flight-director interval GET 055:46:46–062:06:54 with a three-minute guard. These rules catch known copies of an exchange. Alternate restorations and rebroadcasts still require an audit before evaluation. [Mission and review reservations](scripts/build_flight_training.py)

## 3. Earlier candidate corpus

**Table 1. Recording coverage and review candidates.** Recording-hours include silence, overlap, and repeated transmissions. Candidate hours sum the duration of the selected clip intervals, including padding. The duration of distinct, intelligible speech across the archive has not been independently measured.

| Quantity | Observation | Scope |
|---|---:|---|
| Catalog inventory | 793 recordings · 1,948.00 raw hours | Durations from catalog frame counts and rates |
| Verified source audio | 793 recordings · 1,944.70 hours | Decoded frame counts for 34 MP3s explain the difference |
| Recognized segments examined | 441,619 | 12,062 chunks from the 793 catalog recordings |
| Recordings considered | 810 | Catalog plus 17 Apollo 15 recordings from the U.S. National Archives |
| Unified review dataset | **31,575 clips · 27.593 candidate hours** | One clip per mission event after checks and reservations |
| Current fine-tuning export | See the [historical-source build report](dataset/historical/report.json) | Whisper clips linked to a historically transcribed exchange |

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

The candidate selection reconciled 35,827 input records. These comprised 29,470 previously selected exact-match or single-disagreement records and 6,357 segments investigated for two or three disagreements. Of those 6,357, 2,105 qualified. The remaining 4,252 each have one recorded exclusion reason. Of these, 1,181 contained an abstention, 8 failed clip timing or boundary checks, 1,359 fell outside the allowed flight window or within a reservation, and 1,704 repeated a mission event already represented. Among the 82 single-disagreement keeps, 23 have no matching historical edition recorded. The current export checks whether the exchange is covered by a journal or PDF and preserves resolved HGX word decisions.

### Tape-clock agreement with historical timestamps

![Apollo 11 reel 173-AAA. Matched phrases pair tape time with historical transcript time. The upper plot shows the validated clock, and the lower plot shows its errors on held-out matches.](docs/figures/figure04_timing_curve.png)

**Figure 4. Mapping Apollo 11 reel 173-AAA to Ground Elapsed Time.** This recording contains commentary and space-to-ground calls. A six-word sequence near the start of a Whisper segment at tape time **00:24:10.51** identifies line 8,408 of the historical mission transcript, stamped **GET 102:35:47**. Each such match supplies a pair of times. The clock groups fitting pairs in two-minute bins and interpolates their median offsets within validated spans. The circled pair was held out. The curve predicted **GET 102:35:47.72**, 0.72 seconds later than the transcript stamp. [Vector figure](docs/figures/figure04_timing_curve.svg) · [Figure generator](scripts/draw_timing_curve.py)

The reel yielded 162 unique phrase matches. Of these, 120 fitted the clock, 21 were reserved for validation, and 21 were held out for testing. Nearby anchors supplied estimates for 15 of the 21 test matches. Using the curve when that lookup had no estimate increased coverage to 17 of 21. Both additional estimates were within 0.72 seconds of their transcript stamps. Across the catalog, 239 reels had a validated curve span. Of 5,931 held-out matches, nearby anchors alone covered 4,359 and the combined method covered 4,509. Of the 150 additional predictions, 146 were within ten seconds. This test measures agreement with historical timestamps on recognizable phrases. It leaves clock accuracy in long stretches without anchors unresolved.

## 4. Planned recognition experiment and limitations

Fine-tune **distil-whisper/distil-large-v3.5** on the historical-source training split. The primary comparison is the stock distil-large-v3.5 checkpoint. Stock Whisper large-v3 is an optional **evaluation-only** comparison. Freeze the evaluation recordings, references, text normalization, and decoding settings before testing. Choose the adapted checkpoint on validation audio. To isolate the value of the historical corrections, a second distil-large-v3.5 training condition could use the original Whisper words on exactly the same intervals. [Distil-large-v3.5 model card](https://huggingface.co/distil-whisper/distil-large-v3.5) · [Whisper large-v3 model card](https://huggingface.co/openai/whisper-large-v3)

The validation and test manifests apply the same historical-source rule to those hours on every mission. Scores against these references measure agreement with archival wording. Optional listening studies can independently measure acoustic correctness.

Report paired word error rates and uncertainty by recording or mission-time block. Count number and callsign errors separately. Because transcript matching favors speech the stock recognizer already handles, also evaluate continuous held-out audio for missed turns and words emitted in silence. On Mission Control loops, distinguish a controller speaking in the foreground from a rebroadcast spacecraft call. The corpus yield and clock measurements above establish neither a recognition gain nor transfer to controller speech.

## 5. Reproducibility

The published repository includes source for recognition, historical matching, timing, and clip selection. The audio, reference snapshots, decision receipts, local review application for the unified dataset, and candidate records are held separately. Reconstructing the dataset requires the same frozen inputs and review reservations.

Each candidate retains its source checksum and native frame interval, original Whisper text, proposed wording, mission event, and proposed and applied edit counts. Records with word decisions retain their decision identifiers. The build checks the input manifest digests, replays the saved multiword decisions, and reconciles event IDs and overlapping intervals. A separate exclusion ledger identifies withheld records. The canonical candidate manifest has SHA-256 `d7c071114f178f85bbcea13792ace0ec27f2b0a20cf53c82c18a7efc8917ae78`. That manifest preserves the earlier machine proposals. The training loader accepts the separate source-linked export. Structural verification and sample audio playback do not measure acoustic correctness.

## Repository layout

Run every command from the repository root.

| Path | Contents |
|---|---|
| `scripts/` | Pipeline: source preparation, Whisper runs (`run_sg.py`, `run_flight_corpus.py`), HGX correction (`sg_hgx.py`, `hgx_*.py`), dataset builds (`build_*.py`, `training_data.py`) and the figure generator |
| `scripts/sources/` | Acquisition and audit of mission audio and transcripts. `write_apollo_source_report.py` regenerates `docs/APOLLO_SOURCE_MATERIAL.md` |
| `scripts/review/` | Answer-key listening server (`review_transcripts.py`, port 8765), its UI in `ui/`, the per-label-type check (`label_check.py`) and the review-feedback diagnostics |
| `tests/` | `uv run python -B -m unittest discover -s tests` |
| `docs/` | Run, data and source-material notes, figures |
| `inputs/`, `runs/`, `dataset/` | Frozen inputs, run outputs and exported manifests |

## Running the servers

Dependencies are declared in `pyproject.toml` and locked in `uv.lock`. Run `uv sync` once. `uv run` keeps `.venv/` in step with the lock afterwards. The Apollo 15 engine, imported from the sibling `../Apollo_15` checkout, shares these dependencies, so its pins are mirrored here. FFmpeg must be on `PATH` for audio playback.

Transcript search, at http://127.0.0.1:8770/. The first `serve` builds `runs/sg/transcripts.sqlite3` if it does not exist. Run `index` to rebuild it.

```sh
uv run python -B scripts/search_transcripts.py serve
uv run python -B scripts/search_transcripts.py index
```

Answer-key listening review, at http://127.0.0.1:8765/. It also needs the Apollo 15 audio reader in the sibling `../Apollo_15` checkout.

```sh
uv run python -B scripts/review/review_transcripts.py
```
