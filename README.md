# Whisper Apollo Fine-tuning: Building Traceable Labels from Mission Audio

**Research report · evidence snapshot: 29 November 2026**

## Abstract

Historical Apollo recordings provide domain-specific speech for adapting automatic speech recognition, but recording duration is a poor proxy for trustworthy supervision. This project constructs training pairs from complete Whisper segments, archival transcript readings, source-frame word alignments, and GLM 5.3 Flash for bounded text-only adjudication. The implemented correction path permits one proposed word substitution per eligible segment; it preserves the existing acoustic interval and can abstain. The Apollo 15 build contains 3,866 accepted clips across training, validation, and test, totaling 2.954 hours. A separate, incomplete Apollo 7–17 training export contains 24,226 clips totaling 20.657 hours at its recorded snapshot. These are machine-accepted labels, not a corpus-wide listening certification. We describe provenance, selection, leakage controls, and a proposed evaluation of adapted Whisper against its stock parent and stock large-v3. No fine-tuning accuracy gain, accepted-label precision, or deployment speedup is established here. Multiword correction remains a proposal without implementation or validation.

## 1. Scope and evidence

The target is English mission speech, initially space-to-ground dialogue, with eventual evaluation on foreground Mission Control conversation. Vocabulary transfer to controller loops is a hypothesis: recognition of a rebroadcast spacecraft call does not establish recognition of the controller speaking over it.

The report follows the methods-and-evidence structure of the companion [Apollo 15 restoration study](https://github.com/bfeist/Apollo_15). Audio restoration, transcript matching, label acceptance, and model adaptation are separate stages. This repository contains the label-construction and review code; parts of the recognition runtime are supplied by the companion Apollo 15 project.

Three duration measures must remain separate:

- **Raw recording-hours** count elapsed file duration, including silence, commentary, simultaneous tracks, overlaps, and repeated transmissions.
- **Usable speech-hours** require an explicit definition of intelligible target speech, speech coverage, and duplicate handling. A corpus-wide audited total has not been established.
- **Accepted label-hours** sum exported clip intervals after the implemented selection and holdouts. They include short context padding and are not a measurement of unique, fully verified speech.

**Table 1. Observed processing scale and its denominators.** The catalog processing snapshot and training export are separate observations. Their recording counts differ in scope and time; the rows are not a single retention funnel.

| Observation | Count or duration | Interpretation |
|---|---:|---|
| Apollo 7–17 catalog | 793 recordings; approximately 1,948.0 raw hours | Selected recording inventory, not labeled speech |
| Read-only processing snapshot | 488 of 793 catalog recordings; 1,454.81 raw hours covered | Processing coverage of that catalog |
| Whisper segments in that processing snapshot | 333,547 segments; 394.56 hours | Summed segment duration, including timing issues |
| Aligned, clock-confirmed subset | 201,261 segments; 162.18 hours | Technical eligibility evidence; no independent speech or wording certification |
| Crewed-flight training export at 08:27 UTC, 29 November | 24,226 clips; 20.65658 hours | Machine-accepted training intervals from 481 recording publications; 329 remain in its 810-recording scope, which includes 17 Apollo 15 NARA recordings |

The first four observations are read-only inventory summaries. The export values come from the aggregate build record `dataset/flight/report.json`; the fixed Apollo 15 values below come from `dataset/report.json`. These records and the underlying inputs are local research artifacts excluded from the public source checkout. Public figures and tables preserve the cited aggregate snapshot. No audio, transcript payloads, or local service addresses are embedded in this README.

## 2. Methods and provenance

### 2.1 Source identity and coordinates

Reference material includes technical mission transcripts, mission master utterance tables, timed [Apollo Flight Journal](https://apollojournals.org/afj/) and [Lunar Surface Journal](https://apollojournals.org/alsj/) speech, and explicit human wording decisions where available. Commentary and stage directions are not spoken labels. Journal and printed readings can disagree; optical character recognition can also introduce errors. An exact match establishes agreement between selected texts, not independent truth against sound.

A source is identified by its recording checksum, format, native sample rate, channel or mix, and restoration version. Store clip cuts as half-open native-frame intervals, `[start_frame, end_frame)`. Ground Elapsed Time (GET) locates the exchange in mission time; it does not replace the recording's sample clock. Retimed audio needs its own identity and time map. MP3 bounds use the decoded frame count recorded during transcription.

The [source runner](run_sg.py), [Apollo 15 builder](build_dataset.py), and [tape-clock estimator](tape_clock.py) preserve or check these relationships. The clock estimator accepts locally validated spans and stops at their supported boundaries. A clock fitted to transcript matches cannot independently prove that the transcript is correct.

### 2.2 Recognition, matching, and clipping

![Pipeline from source audio and reference readings through recognition, matching, bounded label decisions, and held-out exports. Training and evaluation are proposed.](docs/figures/figure01_pipeline.png)

**Figure 1. Corpus-construction pipeline.** Solid paths describe implemented processing; the dashed stage is the proposed model experiment. The source recordings and reference snapshots remain separate from the public code. GLM 5.3 Flash is invoked only for eligible disagreements. Exact matches and exclusions are resolved by code. [Editable SVG](docs/figures/figure01_pipeline.svg).

The existing timing pipeline uses English distil-large-v3.5 recognition, speech detection, and a CTC word aligner. The documented run uses batch 16, beam 1, CUDA FP16, and a speech-detection threshold of 0.12. These are processing settings, not an accuracy benchmark. The aligner supplies times for recognized words; it cannot establish that all audible words were recognized.

The builder retrieves a unique complete segment near an existing timing anchor or a supported tape-clock estimate. An anchor may describe only the beginning of a longer utterance, so its short interval is not used as the complete training clip. A sufficiently long complete segment may match a unique contiguous excerpt of a longer reference. Unresolved joins, competing matches, ambiguous markup, and flagged timing stay outside acceptance.

For the Apollo 15 clock-and-text route, the search is within 20 seconds of mapped GET and requires at least six recognized tokens and one matching event. The broader mission matcher searches a nearby time window and rejects equally good competing readings. These routes share bounded correction logic but have different matching details; their yields should not be treated as the same experiment.

Clipping uses the first and last aligned word frames with up to 200 ms of padding per side. Narrow gaps are divided at their midpoint. The code rejects invalid bounds, nonmonotonic word starts, flagged alignment, overlap with neighboring segments, and clips outside 0.35–30 seconds. The [audio loader](training_data.py) reads only the requested interval, averages channels, and resamples to 16 kHz mono. Text labels contain no timestamp-token targets.

### 2.3 The implemented GLM 5.3 Flash baseline

This step uses [GLM 5.3 Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) as a text-only adjudicator, not an acoustic recognizer or a human answer key. **HGX** is the project’s shorthand for the serving instance, not the model name. The [candidate rules](build_dataset.py), [GLM adjudication prompt and response schema](hgx_edits.py), and [mission-level application and replay audit](sg_hgx.py) constrain what it may change.

![Decision diagram for exact matching, single-substitution eligibility, and GLM replace, keep, or abstain outcomes.](docs/figures/figure02_hgx_decisions.png)

**Figure 2. Implemented label decisions.** A replacement is a code-generated, source-supported one-for-one word proposal in a segment of at least five comparable tokens. Detected numerical and sensitive-token changes are excluded before adjudication; the prompt also instructs abstention on readback, negation, and call-sign risk. Newly added mission clips with a keep enter the crewed-flight export only with a matching reference for the complete segment. Legacy Apollo 15 imports have exceptions described below. An abstention or unresolved case supplies no training label. [Editable SVG](docs/figures/figure02_hgx_decisions.svg).

The model receives the current wording, proposed substitution, reference readings, speaker, and neighboring recognition as context. Its response selects an existing candidate ID and `replace`, `keep`, or `abstain`; it cannot return an arbitrary sentence or a new timestamp. Code applies a replacement at the permitted word position. In the mission-level path, that token must correspond to one unflagged aligned word. The original frame endpoints remain unchanged.

Decision receipts bind inputs, model identity, and protocol or run signature. The replay audit compares the output with the original recognition and checks the permitted edit and original frames. This establishes edit integrity. It does not establish acoustic correctness. The original Apollo 15 builder can also retain an HGX keep without a matching edition, marking its reference as `asr`. The combined exporter imports eligible legacy training rows before enforcing its stricter reference-support gate on newly added mission clips. Those exceptions remain machine-accepted, not reference-verified. Likewise, the sensitive-token filter is a bounded rule set, not a guarantee that every high-consequence change is detected.

### 2.4 Splits and leakage controls

Apollo 15 validation occupies GET hours 104–120 and test occupies 144–160, with a three-minute exclusion on either side of each boundary. Other eligible intervals are training candidates. The original builder keeps at most one clip per reference event, preferring eligible Internet Archive examples before adding NARA examples for uncovered events.

The [crewed-flight exporter](build_flight_training.py) additionally reserves saved listening reviews and the pending per-mission sample, excludes their source-frame overlaps, and keeps a 45-second neighborhood around reserved times out of training. It reserves the Apollo 13 flight-director interval GET 055:46:46–062:06:54, with a three-minute guard, across its feeds. It also applies the shared GET block rule to other missions; those excluded blocks do not by themselves create new validation manifests.

Event IDs, recording hashes, and interval checks prevent specific duplicates. They cannot guarantee that every rebroadcast, alternate restoration, overlapping reel, or different-channel copy of the same exchange has been found. A frozen evaluation set must be audited across those copies before a model-quality claim. [Kaushik et al. (2017), §§2.1 and 2.3](https://www.isca-archive.org/interspeech_2017/kaushik17_interspeech.pdf), document recorder handoffs and transmission overlap across Apollo tracks.

## 3. Observed corpus results

**Table 2. Fixed Apollo 15 build, including Internet Archive and NARA.** Hours are exported clip duration, rounded here to five decimal places. These splits are separate from the later combined training export and must not be added to it.

| Split | Accepted clips | Accepted label-hours |
|---|---:|---:|
| Training | 2,988 | 2.34851 |
| Validation | 272 | 0.18718 |
| Test | 606 | 0.41874 |
| **All splits** | **3,866** | **2.95443** |

Across these three splits, the build reports 3,228 Internet Archive and 638 NARA clips. Label methods comprise 3,472 reference matches, 274 HGX replacements, and 120 HGX keeps. Of those keeps, 78 name an archival reference and 42 are marked `reference="asr"`, without an exact supporting edition in the manifest. These counts describe selection methods, not error rates. They include multiple collections and should not be confused with the 336-candidate Internet Archive adjudication queue alone.

![Horizontal bars of accepted training clip hours for Apollo missions 7 through 17; Apollo 17 has the largest contribution and Apollo 7 has zero exported clips at this snapshot.](docs/figures/figure03_accepted_hours.png)

**Figure 3. Accepted training duration by mission at the 08:27 UTC export snapshot on 29 November 2026.** Bars sum to 20.657 hours from 24,226 clips, after the exporter's current reservations. Durations include clip padding. Apollo 7's zero is an export outcome, not evidence that its recordings contain no usable speech. The export is incomplete and the bars are neither raw recording-hours nor a model-performance comparison. Values are reproduced in Table 3. [Editable SVG](docs/figures/figure03_accepted_hours.svg).

**Table 3. Numerical values underlying Figure 3.** Mission totals are rounded independently; the overall total uses the unrounded report values.

| Mission | Accepted training clips | Accepted label-hours |
|---|---:|---:|
| Apollo 7 | 0 | 0.000 |
| Apollo 8 | 1,131 | 0.999 |
| Apollo 9 | 1,958 | 1.517 |
| Apollo 10 | 221 | 0.171 |
| Apollo 11 | 1,532 | 1.442 |
| Apollo 12 | 2,244 | 1.784 |
| Apollo 13 | 2,603 | 2.675 |
| Apollo 14 | 1,252 | 1.200 |
| Apollo 15 | 4,500 | 3.700 |
| Apollo 16 | 2,480 | 1.934 |
| Apollo 17 | 6,305 | 5.234 |
| **Total** | **24,226** | **20.657** |

An aggregate check of the combined manifest found 23 legacy HGX keeps still marked `reference="asr"`. These clips are included in the reported totals; the newer keep gate does not retroactively certify them. They should be independently checked or excluded in a future quality-controlled training build.

The Apollo 15 row in Table 3 comes from the later combined export, which includes additional published material and applies its own review reservations. It is not the training row of Table 2.

### 3.1 A tape-clock match, from phrase to prediction

![Apollo 13 reel 426-AAA track 3: a matching phrase anchors file time to mission time; accepted clock spans and held-out residuals show where interpolation can be used.](docs/figures/figure04_timing_curve.png)

**Figure 4. Apollo 13 reel 426-AAA, track 3.** A distinctive six-word sequence links local Whisper segment time **01:20:07.83** to **GET 125:53:29** in the historical master transcript. Plotting GET minus tape time, relative to the main offset, makes the small variations visible. The display does not imply that every variation is physical tape-speed drift. Separate spans are built from nearby consistent fit anchors; their median offsets in 120-second bins become knots, with linear interpolation between them. A span needs at least three validation anchors and no validation error over 10 seconds. There is no curve extrapolation beyond accepted knots. [Editable SVG](docs/figures/figure04_timing_curve.svg) · [Figure generator](docs/draw_timing_curve.py).

The plotted example was not used to fit or validate the curve. Its predicted GET is about 0.19 seconds earlier than the transcript stamp. Across 58 held-out phrase matches on this track, the nearby-anchor lookup predicted 51; using the curve only when that lookup could not predict brought coverage to 57. All six added predictions were within 1.26 seconds of their transcript stamps. The curve itself predicted 33 anchors; errors on those 33 are plotted. Blank or rejected spans have no curve prediction, but may still have a nearby-anchor lookup.

In a separate early timing study, the same lookup-plus-fallback design increased coverage from **1,729 to 1,803 of 2,196 held-out tape/line observations**. All 74 added predictions were within 10 seconds of the transcript time. These tests measure agreement with the held-out historical transcript stamps on recognizable calls, not independent timecode accuracy, HGX wording, or coverage of long anchorless stretches.

## 4. Evaluation and limits

### 4.1 What remains unmeasured

No training run, paired model WER comparison, or full-reel deployment benchmark is established by the evidence reported here. There is no measured corpus-wide accepted-label precision or independently audited usable-speech total. Matching and HGX decisions share textual evidence with the labels; scoring a recognizer against those labels alone measures agreement with that evidence.

Conservative matching favors speech the baseline already recognizes and transcripts already cover. Difficult speech, omitted turns, silence hallucinations, weak foreground voices, and long unanchored spans are underrepresented. A CTC alignment can be internally valid while the wording or clip boundary is wrong. Good performance on accepted space-to-ground clips therefore cannot establish full-archive coverage or controller-loop transfer.

### 4.2 Proposed model experiment

The existing [listening review implementation](review_transcripts.py) is assisted review: it immediately shows the proposed wording. An independent answer key requires reviewers to record and save a blind transcription from audio before revealing either machine reading, then assess clip edges and retain unusable clips in the accounting. The 5 validation and 14 test clips marked as ASR-only legacy keeps are not independently verified by their manifest labels. Report whole-clip correctness, accepted-edit precision, errors fixed and introduced, and confidence intervals with their denominators. Hand-picked diagnostic cases and random accepted-set samples answer different questions.

The proposed first adaptation target is `distil-whisper/distil-large-v3.5`, corresponding to the model family used by the timing pipeline. Compare its adapted weights with the stock parent and stock `openai/whisper-large-v3` on the same frozen, independently checked audio. Select checkpoints and prompt rules on development material, then score the test set once.

Report word error rate as `(substitutions + deletions + insertions) / reference words`, with one fixed normalization policy and paired uncertainty by recording or mission-time block. Also report corrected-term recovery, number and call-sign errors, and foreground controller speech separately from relayed speech. An ablation using original ASR text for the same corrected training intervals can test the contribution of HGX labels.

Pre-cut clips test recognition conditional on a selected interval. Continuous held-out audio is needed to measure missed speech and hallucinations during silence. Measure source-audio seconds per wall second, peak memory, and the complete recognition-plus-alignment runtime before claiming a speed benefit. There is no implemented fine-tuning trainer or validated adapter recipe in this repository.

## 5. Proposed multiword extension

**Not implemented or validated.** The baseline above handles one-for-one substitutions. It does not perform multiword rewrites, word insertions or deletions, cross-segment reconstruction, or recovery of a wholly missed turn.

A preliminary read-only screen of currently unmatched clips found 6,359 same-length segments with two or three substitutions, totaling 7.48 candidate hours before adjudication or deduplication. Keeping the longest segment per reference line gave 5,650 distinct lines and 6.70 hours. These are search opportunities from a partial snapshot, before holdouts, listening, or full eligibility checks. No labels were accepted from this screen, no sensitivity gate was removed, and HGX was not rerun. The screen is a subset, not a forecast of recoverable training hours or an upper bound on all future work.

A future experiment could expose only deterministic candidate spans, require explicit source support, preserve disfluencies, and retain an abstention path. Several words mapping to one term would require a defined interval policy; changes in token count would require new timing validation. Pilot output should remain separate from the published baseline and be evaluated on fresh held-out audio for both repairs and regressions. More candidate hours alone would not establish better supervision. The [multiword pilot note](docs/multiword-pilot.md) records the screen and how to reproduce it. Thousands of labeled hours would require separately audited coverage of the multitrack controller recordings, not just a looser rule on this queue.

## 6. Reproducibility

### 6.1 Public source and local prerequisites

The public checkout contains Python source, `review_ui/`, this report, and original figures. The research inputs, source recordings, generated manifests, decision receipts, and run artifacts are not distributed here. A fresh clone is therefore sufficient to inspect the method but cannot reproduce the reported corpus without separately obtained source material and matching snapshots.

The loader and builders use Python 3.10+, NumPy, SciPy, and SoundFile. The recorded initial data environment used NumPy 2.0.2, SciPy 1.15.3, and SoundFile 0.13.1; the minibatch integration used PyTorch 2.8.0 and Transformers 4.57.1. These are historical environment observations, not a complete dependency lock. Recognition additionally depends on the companion Apollo 15 runtime, its model weights, faster-whisper, the CTC aligner, FFmpeg, and compatible GPU software.

For a reconstruction, preserve source checksums and frame layouts; reference editions, event IDs, and snapshot digests; recognition settings and receipts; clock-map versions; the GLM model/version, prompt, and decision signatures; review reservations; and exact split manifests. Configure source locations for the reproducing system. Existing combined manifests require audio-location remapping when moved. That changes the serialized manifest digest without necessarily changing which examples were selected. Compare reconstructed records by source checksum, frame interval, event ID, label, and split independently of machine paths. Use a compatible endpoint serving GLM 5.3 Flash. Set the endpoint, credentials, and its actual served model ID or alias using [.env.example](.env.example). Keep real values outside public artifacts. Rebuilding from saved decisions can avoid new inference, but changed or missing candidate decisions require an explicit new adjudication run.

### 6.2 Offline rebuild and checks with matching local artifacts

The following commands are for a separate reproduction workspace with the required snapshots, saved decisions, source audio, and dependencies already provisioned. They rebuild outputs or read recordings; they are not a download or training recipe.

```powershell
# Reconstruct the fixed Apollo 15 export from saved evidence.
python -B build_dataset.py
python -B training_data.py --check-clips

# Reconstruct the available crewed-flight training export.
python -B build_flight_training.py --target 100
python -B training_data.py --check-clips --dataset dataset/flight
```

The [manifest verifier](training_data.py) checks declared hashes, counts, IDs, split fields, frame bounds, and nonoverlapping intervals on each source, then decodes the clips. The [HGX replay verifier](sg_hgx.py) separately checks bounded edits against original recognition. Neither check replaces independent listening or a cross-recording duplicate audit. Preserve the review database and sample policy as well as the source snapshots to reproduce the combined export.

No rebuilding, inference, audio decoding, active-job changes, or model training was performed for this documentation revision. Verification of this revision concerns document links, figure rendering, aggregate arithmetic, and the allowed file scope.

### 6.3 Snapshot fingerprints and figure data

The quoted aggregate reports were read on 29 November 2026. The Apollo 15 report was last written on 28 November; the combined export was last written at approximately 08:27 UTC on 29 November. Later local builds may legitimately differ.

| Local evidence artifact | SHA-256 of the cited bytes |
|---|---|
| `dataset/report.json` | `2e0bc7194c1c7e03927d213691832a7d45bd6033db7f84c8f4c7d742fda609ec` |
| `dataset/flight/report.json` | `127a5c71f8d60f8dc8fc7907ff12062c82a230549ee6e8807df63ef00e646bd2` |
| Apollo 15 training manifest, digest declared by its report | `5a5536b96697ad2e4a23ce9d9a3e6cc6e8bdd164d7811202c74397af4a96d684` |
| Crewed-flight training manifest, digest declared by its report | `e2e3db8cd5ce0680e663abbf8d825fc1a5a5d8a63f827eaa1faf0000b75b6bd9` |

Figures 1–2 are original schematics of the linked implementation. Figure 3 is an original plot of the cited export's aggregate hours and counts; Table 3 provides the accessible numerical values. Figure 4 reproduces the saved clock from hash-checked Whisper receipts and the matching historical reference snapshot. Each figure is supplied as a PNG and an editable SVG under `docs/figures/`. The SVG for Figure 3 retains the unrounded aggregate values in its metadata. Apart from the six-word historical example in Figure 4, no transcript text or audio is included.
