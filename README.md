# Fine-tuning distil-large-v3.5 on Apollo mission audio

## Abstract

The goal is to transcribe the Apollo 30-track Mission Control audio archive as accurately as possible without routine manual transcription or correction. The archive has no comprehensive human-written transcript. This repository builds training examples for **distil-large-v3.5** by pairing a separate collection of Apollo space-to-ground recordings with the original typewritten transcripts of those calls.

Whisper transcribes each space-to-ground recording. A word aligner locates the recognized words in the audio, and mission time links the segment to a historical transcript. When the two readings differ at one eligible word, a text-only model can select the historical word, retain the Whisper word, or abstain. Across Apollo 7–17, the resulting training corpus contains **29,470 machine-labeled clips spanning 25.134 hours**. A separate study of 6,357 segments with two or three disagreements contributed no training labels. Fine-tuning and evaluation are planned. The evaluation will compare the adapted distil-large-v3.5 with the stock model on the same independently transcribed audio.

## 1. Motivation

The 30-track recordings preserve conversations among flight controllers on internal voice loops. This archive is much larger than the collection of spacecraft-to-ground calls used here. The typewritten transcripts of those calls provide examples of mission vocabulary, including callsigns, instrument names, and numerical readbacks. The planned experiment will test whether learning from those examples improves recognition of controllers speaking on the loops. A spacecraft call can also be heard on a controller loop as a rebroadcast. Evaluation must distinguish those calls from controller speech and keep all copies of an exchange in the same split. [Apollo 15 restoration project](https://github.com/bfeist/Apollo_15) · [Kaushik et al., Interspeech 2017](https://www.isca-archive.org/interspeech_2017/kaushik17_interspeech.pdf)

The space-to-ground recordings come from Apollo audio collections at the Internet Archive and the U.S. National Archives. Technical air-to-ground transcripts, mission utterance tables, and timed speech in NASA’s flight and surface journals offer a second reading of a call, often with a speaker and Ground Elapsed Time (GET). A printed edition may omit a turn, a journal may include editorial commentary, and two editions may disagree. We use spoken passages to propose specific corrections. Agreement between texts alone cannot determine what was audible. [NASA Apollo Lunar Surface Journal and Apollo Flight Journal](https://www.nasa.gov/history/alsj-and-afj/)

## 2. Methods

### Linking a recorded call to its historical wording

The recognizer uses English distil-large-v3.5 with beam size 1, batch size 16, and FP16 inference. A wav2vec CTC aligner assigns times to its words. Where the reel clock and mission clock differ, recognizable phrases at known mission times provide local anchors. The matcher searches near the inferred GET for a historical line that shares words with the **complete Whisper segment**. A unique contiguous excerpt of a longer line can qualify. Competing matches, uncertain clock estimates, and flagged word timings can each disqualify a segment. [Source processing](run_sg.py) · [Tape clock](tape_clock.py) · [Reference matching](build_dataset.py)

![Mission audio supplies Whisper words and wav2vec timings. Mission time and shared words identify a historical transcript line. Exact agreement bypasses GLM. An eligible disagreement offers GLM one historical word to choose or decline.](docs/figures/figure01_pipeline.png)

**Figure 1. How a historical transcript supplies a correction.** In the invented excerpt, Whisper reads “check” and the transcript reads “test.” Code proposes that specific substitution. GLM 5.3 Flash reads the segment, historical reading, proposed change, speaker, and neighboring Whisper text. It receives no audio. If the texts already agree, the segment goes directly to clip and split checks. [Vector figure](docs/figures/figure01_pipeline.svg)

### Resolving disagreements without changing the recording

For a proposed correction to enter the training corpus, the two readings must agree apart from a single substitution in a segment of at least five comparable words. The mission matcher requires one aligned, unflagged word at the disputed position. Rules screen numerical and sensitive wording changes, and the model is instructed to abstain on uncertain callsigns, negations, and readbacks. Its permitted answers are **replace**, **keep**, and **abstain**. The program applies a replacement at the specified position and checks that the original word times survive. An abstention withholds the segment. For a newly selected keep, the exporter looks for a transcript edition that supports the entire retained wording. [Decision rules and model prompt](hgx_edits.py) · [Application and replay checks](sg_hgx.py) · [GLM 5.3 Flash model card](https://huggingface.co/zai-org/GLM-5.3-Flash)

![Two branches compare one proposed substitution for training with two or three for the review pilot. Both allow only replace, keep, or abstain at each proposed word. Only the single-word branch can contribute training labels.](docs/figures/figure02_hgx_decisions.png)

**Figure 2. What changes when a line contains several disagreements.** The separate pilot requires a unique time-matched historical line, at least five unchanged words, and two or three eligible substitutions covering at most 30% of the words. GLM sees the original segment, its neighbors, the historical line, and the fixed proposals. Each decision applies to one aligned word. Neither procedure permits insertions, deletions, sentence rewrites, or changes to the audio interval. [Vector figure](docs/figures/figure02_hgx_decisions.svg)

### Defining the clip and protecting the splits

A clip is identified by its source checksum, channel or mix, native sample rate, and half-open frame interval. The builder cuts from the first to the last aligned word with up to 200 ms of padding on either side, respects adjacent segments, and accepts clips from 0.35 to 30 seconds. The loader resamples the interval to 16 kHz mono. The training label contains the selected wording. [Clip builder](build_dataset.py) · [Audio loader](training_data.py)

Apollo 15 reserves GET hours 104–120 for validation and 144–160 for test, with three-minute guards. The combined training export excludes the shared mission-time blocks, reserved review examples and their neighborhoods, duplicate mission events, and overlapping source frames. It also reserves the Apollo 13 flight-director interval GET 055:46:46–062:06:54 with a three-minute guard. These rules catch known copies of an exchange. Alternate restorations and rebroadcasts still require an audit before evaluation. [Training export and exclusions](build_flight_training.py)

## 3. Corpus results

**Table 1. Recording coverage and training yield.** Recording-hours include silence, overlap, and repeated transmissions. Label-hours sum selected clip intervals, including padding. The archive-wide duration of distinct, intelligible target speech has not been independently measured.

| Quantity | Observation | Scope |
|---|---:|---|
| Catalog inventory | 793 recordings · 1,948.00 raw hours | Durations from catalog frame counts and rates |
| Verified source audio | 793 recordings · 1,944.70 hours | Decoded frame counts for 34 MP3s explain the difference |
| Recognized segments examined | 441,619 | 12,062 chunks from the 793 catalog recordings |
| Recordings considered for export | 810 | Catalog plus 17 Apollo 15 recordings from the U.S. National Archives |
| Training corpus | **29,470 clips · 25.134 label-hours** | Eligible clips after reservations, deduplication, and split checks |

![Training label-hours by Apollo mission, with clip counts alongside each bar. Apollo 17 contributes the most, at 6,474 clips and 5.380 hours. No Apollo 7 clips passed selection.](docs/figures/figure03_accepted_hours.png)

**Figure 3. Final training yield by mission.** The bars measure selected audio duration. Apollo 17 supplied 5.380 hours and Apollo 15 supplied 3.884. A mission with zero accepted clips can still contain speech. [Vector figure](docs/figures/figure03_accepted_hours.svg)

Of the exported labels, **25,288** came from matching wording, **4,100** used one historical-word replacement, and **82** retained the Whisper reading. Of the 82 keeps, 23 Apollo 15 labels have no matching historical edition recorded. The combined exporter withheld 5,615 additional keep candidates that lacked edition support. Two common reasons for exclusion earlier in matching were failure to find a corresponding line (181,682 segments) and an unconfirmed mission clock (157,522). These counts describe selection. Estimating how often an accepted label is acoustically correct requires listening.

The multiword pilot examined a fixed subset of **4,640 two-word** and **1,717 three-word** candidates, spanning 7.486 hours in total. Across their 14,431 disputed positions, GLM chose the historical word 7,811 times, kept the Whisper word 4,370 times, and abstained 2,250 times. **Zero pilot labels entered the training corpus.** The candidate hours measure what the pilot examined and cannot be added to the training yield.

### Tape-clock agreement with historical timestamps

![Apollo 13 reel 426-AAA, track 3. Phrase matches anchor tape time to mission time. Supported clock spans and held-out residuals show where the curve can predict GET.](docs/figures/figure04_timing_curve.png)

**Figure 4. A held-out phrase on an Apollo 13 reel.** A six-word sequence at tape time 01:20:07.83 matches a transcript stamp of GET 125:53:29. The clock predicted it 0.19 seconds early. The plot shows the change in offset relative to the main tape-to-mission offset. Interpolation uses locally validated spans and stops at their endpoints. [Vector figure](docs/figures/figure04_timing_curve.svg)

On this track, nearby anchors yielded predictions for 51 of 58 held-out matches. Using the curve when no nearby anchor was available raised coverage to 57. All six additional predictions fell within 1.26 seconds of the transcript stamp. Across the catalog, 239 reels had a validated curve span. Of 5,931 held-out matches, nearby anchors alone covered 4,359 and the combined method covered 4,509. Of the 150 additional predictions, 146 were within ten seconds. This test measures agreement with historical timestamps on recognizable phrases. It leaves clock accuracy in long stretches without anchors unresolved.

## 4. Planned recognition experiment and limitations

Fine-tune **distil-whisper/distil-large-v3.5** on the training manifest. The primary comparison is the stock distil-large-v3.5 checkpoint. Stock Whisper large-v3 is an optional **evaluation-only** comparison. Freeze the evaluation recordings, references, text normalization, and decoding settings before testing. Choose the adapted checkpoint on validation audio. To isolate the value of the historical corrections, a second distil-large-v3.5 training condition could use the original Whisper words on exactly the same intervals. [Distil-large-v3.5 model card](https://huggingface.co/distil-whisper/distil-large-v3.5) · [Whisper large-v3 model card](https://huggingface.co/openai/whisper-large-v3)

The fixed Apollo 15 split supplies 272 validation clips (0.187 hours) and 606 test clips (0.419 hours) for independent reference preparation. Its training portion overlaps the combined training corpus. Assisted review shows the proposed text immediately so a reviewer can listen, correct the wording, or flag bad audio quickly. This supports corpus quality control. Model scoring needs references prepared independently from the recordings, including for the 5 validation and 14 test labels that retained Whisper wording without a matching edition.

Report paired word error rates and uncertainty by recording or mission-time block. Count number and callsign errors separately. Because transcript matching favors speech the stock recognizer already handles, also evaluate continuous held-out audio for missed turns and words emitted in silence. On Mission Control loops, distinguish a controller speaking in the foreground from a rebroadcast spacecraft call. The corpus yield and clock measurements above establish neither a recognition gain nor transfer to controller speech.

## 5. Reproducibility

The public repository contains the corpus-building source and figures. Reconstruction requires the separately obtained audio, historical transcript editions, companion recognition runtime, saved timing and text decisions, and the same review reservations. Preserve recording hashes, native frame bounds, mission event IDs, and split assignments when remapping files. With those inputs in a reproduction workspace, rebuild the fixed Apollo 15 manifests and the combined training export, then decode and check all combined clips.

```powershell
python -B build_dataset.py
python -B build_flight_training.py --target 100
python -B training_data.py --dataset dataset/flight --check-clips
```

The reported training manifest has SHA-256 `d56755a92456766a26b9d2d9f78f291db7a9b67765dcfb7acb17661b5cc80c07`. Remapping audio paths can change that digest. The final build verified the manifest digest, row structure, unique IDs, splits, frame bounds, and source-frame overlaps. Its audio check decoded one clip per represented mission/container combination (15 clips). Full decoding is available through the command above. Neither structural verification nor sample decoding substitutes for an independent hearing of the words. [Manifest and decoding checks](training_data.py)
