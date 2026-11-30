# Using the Apollo Whisper training data

Use the [training manifest](../dataset/historical/train.jsonl), [validation manifest](../dataset/historical/validation.jsonl) and [test manifest](../dataset/historical/test.jsonl). Each row contains its native audio frame bounds and training text. Machine labels cite the historical exchange. Listener-approved recuts also record the original interval and the timing verdict. The `historical_reference` field identifies the journal or PDF passage, its GET, URL, document SHA-256 and the word ranges used in each cited row. HGX decisions accompany disputed words. Exact normalized agreement needs no model call. A resolved HGX keep can differ from the source wording. A clip can use part of one typed line or span consecutive lines. Two clips can use different word ranges in the same line. Unsupported speech contributes zero training examples.

## Rebuild and verify

Run these commands from this directory with the Apollo engine environment. Preparing references reads the audited local AFJ and ALSJ chapters and the text layers of the cataloged transcript PDFs. A printed row must contain an explicit day, hour, minute and second followed by an identifiable speaker. Untimed commentary, unreadable stamps and ambiguous editorial markup supply no labels. Some editions and page layouts have no usable timed text in this index.

```powershell
..\Apollo_15\.venv\Scripts\python.exe -Bu scripts/prepare_flight_references.py
..\Apollo_15\.venv\Scripts\python.exe -Bu scripts/build_flight_training.py
```

The second command can run on its own when the source tables already exist. It uses published recognition and HGX results, applies flight, clip, split and duplicate checks, and checks transcript coverage for previously selected single- and multiword clips. Answer-key listening reviews become training rows with `label_method: human_verified` and the heard wording as the label. Clips marked unusable or flagged for audio problems are left out, along with their machine labels. Reviews inside the evaluation blocks stay out of training. GET hours 104–120 and 144–160 on every mission supply the validation and test clips. The answer key also checks each automatic label type (transcript match, one-word HGX replace or keep, multiword HGX decisions) against the 95% wording target. A type that fails stays in training unless you choose to leave it out on the answer key page. The choice is stored in `runs/sg/label_choices.json`, and the build reads it. A completed build checks split hashes and decodes a sample by mission and format. Use `scripts/training_data.py --check-clips` to decode every exported interval. The report gives the resulting counts and hours. [Build report](../dataset/historical/report.json)

### How listening results affect the normal build

The training export withholds a machine label when a gap between consecutive aligned words exceeds both three seconds and half the aligned segment, and that gap contains at least one continuous second removed between speech-detection windows. Wav2vec aligns the joined windows, while the training loader plays the original continuous audio. A gap spanning removed audio can pull a neighboring turn or a long noise lead-in into a training clip. Pauses wholly inside a retained window remain eligible. Validation and test keep their existing timing policy unless a listener has explicitly rejected the audio.

The build also checks contiguous runs of word replacements. HGX must preserve the positions of moving words and the boundaries of joined initials such as “G&N.” A failed check withholds the machine label before it can claim an interval. The build records the clip identity, bounds, label and reason for each held candidate. A different eligible source can still supply the same passage. [Machine holds](../dataset/historical/machine_holds.jsonl) · [Build report](../dataset/historical/report.json)

A listener can approve a new interval for a previously flagged clip by judging the proposed audio against the displayed text. The builder applies the repair only while its source identity, original review and wording agree with the saved evidence. The new row carries its own frame-derived ID and a `timing_repair` record. The original interval stays excluded and the usual split and overlap checks apply to the repair. To publish or withdraw decisions for a completed comparison, rerun the publisher against its saved pilot directory and rebuild the historical export.

```powershell
uv run python -B scripts/review/timing_repairs.py runs/sg/hgx-pilots/listen-revisit-20261129
uv run python -B scripts/build_flight_training.py
```

The Listen app opens an approved cut from either its original link or its new clip ID. The player shows both durations. Context playback highlights the approved interval. A later transcript edit or audio flag is saved against that interval and used on the next historical rebuild. The random queue skips previously unreviewed intervals held for a long gap across speech windows in the published export.

For a held segment, `uv run python -B scripts/review/realign_clip.py sg15/582-AAA/11/42` aligns the complete phrase within each contiguous speech window. The diagnostic records the raw trials and suggests a listening comparison when the best valid cut saves at least three seconds, extends either edge by at most the normal 200 ms of padding, and the adjacent segments do not repeat the phrase. That selection captures seven approvals and one rejection in the development review. The rejected trim retained the next speaker's reply. Independent recognition on ten previously unreviewed recordings found four exact matches after recutting and two on the original intervals. Use these suggestions to prioritize checks of the first and last words. [Listening verdicts](../runs/sg/hgx-pilots/listen-revisit-20261129/listening-results.json) · [Independent replay](../runs/sg/listen-policy-audit/unreviewed-replay.json)

For a broader diagnostic export, add `--screen-alignment --output runs/scratch/alignment-pilot`. This extends timing checks to evaluation rows, flags dominant gaps inside a single speech window and flags weak, disjoint timings. These extra checks can withhold genuine pauses. The report identifies the selected policy.

## Load a training batch

Run this from the project directory. The loader seeks to the requested frames, averages the source channels and resamples to 16 kHz mono float32 in memory. The crewed-flight export uses absolute paths to the archive WAVs and MP3s. In the original Apollo 15 manifests, Internet Archive paths are relative to `F:/Apollo_15_data/raw/audio/Internet Archive`. Set `APOLLO15_WAV_ROOT` or pass `audio_root=` to change that root.

```python
from torch.utils.data import DataLoader
from transformers import WhisperProcessor
from training_data import ApolloDataset, WhisperCollator

train = ApolloDataset("dataset/historical/train.jsonl")
validation = ApolloDataset("dataset/historical/validation.jsonl")
processor = WhisperProcessor.from_pretrained("openai/whisper-small.en")
start_token = processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
collator = WhisperCollator(processor, start_token)
batch = next(iter(DataLoader(train, batch_size=2, collate_fn=collator)))
print(train[0]["text"], batch["input_features"].shape, batch["labels"].shape)
```

Use the processor belonging to the checkpoint you intend to fine-tune. The batch contains Whisper input features and padded text labels with padding masked to `-100`. In a Hugging Face `Seq2SeqTrainer`, pass `train`, `validation` and `collator` as `train_dataset`, `eval_dataset` and `data_collator`. Set `remove_unused_columns=False` so the collator receives the audio and text. With multilingual checkpoints select English transcription in the processor and generation configuration. There are no timestamp-token targets in this export.

The builder and audio loader use Python 3.10+, NumPy, SciPy and SoundFile. The minibatch example also uses PyTorch and Transformers. The initial build used SoundFile 0.13.1, NumPy 2.0.2, SciPy 1.15.3, PyTorch 2.8.0 and Transformers 4.57.1.

The Internet Archive source WAVs matched their recorded SHA-256 checksums during the initial audit. The expanded export checks all 3,866 clip ranges for duplicate events, overlaps and finite, non-silent 16 kHz audio. The validation and test manifest hashes match the Internet Archive release. The NARA audit independently checks the corrected transcripts against the original Whisper receipts and word times. [Build report](../dataset/report.json) · [NARA verification](../runs/sg/hgx-nara/verification.json)

## Inputs to the earlier Apollo 15 reconstruction

| Input | Location and role |
|---|---|
| Apollo 15 reference text | [Utterance events](../inputs/15/scraped_data/utterance_events.tsv), [Flight Journal](../inputs/15/scraped_data/journal_afj.tsv), [Lunar Surface Journal](../inputs/15/scraped_data/journal_alsj.tsv) and [wording review](../inputs/15/review/wording.tsv). The review table links recorded human choices to the corresponding readings. |
| Apollo 15 timing | [Reel inventory](../inputs/15/sg_reels.tsv), [anchors](../inputs/15/sg/sg_anchors.tsv), [piecewise clock maps](../inputs/15/sg/sg_drift_maps.json) and [ASR output](../inputs/15/timing). This snapshot covers 44 selected Internet Archive reels and all 810 chunks of their recorded recognition run. It includes full segments, per-word frame times, source identities, settings and receipts. |
| Apollo 15 NARA | [NARA verification](../runs/sg/hgx-nara/verification.json) lists the 17 recording identities and their original recognition receipts. [Voice-row offsets](../inputs/15/sg/nara_voice_offsets.json) calibrate the IRIG-B clock to the audible voice where the offset was measured. |
| Apollo 11, 13 and 17 | The [Apollo 11](../inputs/11), [Apollo 13](../inputs/13) and [Apollo 17](../inputs/17) folders contain their master utterance tables. Apollo 13 also has the flight-director transcript. Reel-range tables for Apollo 11 and 13 describe the Mission Control recorders. |
| Audio locations | The [recording index](../inputs/recording_paths.tsv) identifies 206 files for Apollo 11, 280 for Apollo 13 and 92 for Apollo 17 under the inspected mission audio directories. It records paths and sizes. These counts include alternate formats, other audio sources and multiple tracks. Apollo 15's reel inventory identifies its WAVs by SHA-256. |

The snapshot manifest gives the origin path, size and SHA-256 of each copied input. The build reads the local text snapshot and the NARA recognizer's existing receipts. All waveform samples remain on their original volumes. [Snapshot manifest](../inputs/snapshot.json)

## How the earlier Apollo 15 release was assembled

1. **Select the recording and the complete Whisper segment.** Match the reel, source identity and settings ID to its published chunk. Check the compressed word-timing payload against the chunk receipt. First use an accepted timing anchor to retrieve a unique nearby recognition segment containing its word sequence. The full segment supplies the spoken text and frame boundaries. The anchor may contain only the opening words.
2. **Recover additional complete matches using the tape clock.** For fitted reels use the calibrated map inside the span supported by anchors. Search technical events within 20 seconds of the mapped segment start. Require at least six ASR tokens and exactly one matching event. One pass found 735 additional accepted clips this way. The timing-anchor route supplied 2,493 after HGX adjudication. The clock pass considers new events and leaves the previous anchor dispositions intact.
3. **Check what the sources support.** Prefer an explicit individual human wording choice. Otherwise compare the printed and corrected journal readings. Use a normalized word sequence for matching and preserve source spelling for the label. A complete ASR segment can be an exact, unique phrase of six or more words within a longer reading. Keep the text corresponding to the actual segment. Discard ambiguous markup, multiple-event joins, problematic timing flags and uncertain wordings. Comparable-length source conflicts stay outside the exact-match path. A matching reference is evidence of wording, with no guarantee that both sources captured every audible word.
4. **Constrain corrections to existing word positions.** A single-word replacement in an utterance of at least five tokens can enter the [HGX queue](../dataset/hgx_candidates.jsonl). It carries the proposed change, word index, archive readings, neighboring recognition text and original audio range. The code holds detected digit, number-word and negation changes out of this automatic path. HGX can select `replace`, `keep` or `abstain`. Code applies the specified substitution or keeps the supported original. A case such as Whisper's “Span” can take the journal's capitalization “SPAN” on a keep. Responses cannot supply new sentences or timestamps.
5. **Cut on the source sample clock.** Use the earliest and latest aligned word frames. Add up to 200 ms of context on each side, dividing narrow gaps at the midpoint. Reject flagged or overlapping segments, nonmonotonic word starts and ranges outside 0.35–30 seconds. The manifest's `start_frame` is inclusive and `end_frame` is exclusive. Frame coordinates refer to the archive WAV at its native sample rate. The `segment` field identifies the chunk and zero-based JSONL row so every word's original endpoint can be recovered.
6. **Reserve evaluation blocks.** Validation covers Apollo 15 GET hours 104–120 and test covers 144–160. Training uses the remaining eligible times. A three-minute guard on both sides of each boundary excludes nearby calls. The build exports at most one clip per transcript event across both collections. It first retains eligible Internet Archive labels, then adds eligible NARA clips for events without a label. The verifier checks event IDs and source intervals for duplicates or overlap.

The build report records accepted hours, label sources by method, exclusions, pending model decisions and output digests. The exclusion ledger makes individual decisions traceable. Most of the original reel time contains pauses, other feeds, or speech that this conservative pass has yet to pair. Larger yields will require handling multiword disagreements and utterances that cross Whisper segments. [Build report](../dataset/report.json) · [Exclusion ledger](../dataset/excluded.jsonl)

## Reproducing earlier machine outputs

Use `scripts/build_dataset.py --output <new-directory>` for the older Apollo 15 reconstruction or `scripts/build_flight_training.py --reconstruct-legacy --output <new-directory>` for the older flight export. The source-linked build above rechecks those machine labels before training. Use `scripts/build_candidates.py --verify` to audit the frozen multiword candidate release.

## Extending to Apollo 11, 13 and 17

The [space-to-ground run guide](SG_RUNS.md) identifies the selected recordings and their Whisper and CTC jobs. Before exporting training clips from a new mission, verify the reel-to-GET mapping and compare complete recognized segments with its reference text. The Apollo 11 and 13 masters mix technical, onboard and public-affairs speech. Apollo 13 also has several simultaneous recordings per reel. On Apollo 17, preserve the mission clock correction already present in the chosen transcript edition and identify repeated or empty GETs. Confirm the mapping with distinctive calls at widely separated times. Source-file identity, full-clip matching, bounded correction and split rules can then be reused. Reserve the Apollo 13 flight-director material for the independent controller test before ingesting any copy of those exchanges for training.
