# Beyond one-word corrections with GLM 5.3 Flash

HGX is the project’s shorthand for the GLM 5.3 Flash serving instance.

## What the baseline actually limits

The one-word limit is enforced twice before the HGX request: the local
reference matcher admits exact readings or a single substitution, and
the proposal builder requires one differing token with a valid aligned
word slot. After inference, the writer and verifier enforce the same
one-slot contract. Changing only the prompt therefore admits no new audio.

## Read-only eligibility screen

A partial run snapshot on 29 November 2026 contained 488 of 793 recordings
and 1,454.81 of the catalog's 1,948.00 raw recording hours. The 333,547
recognized segments summed to 394.56 hours (including timing issues);
201,261 aligned and clock-confirmed segments summed to 162.18 hours.
The export and the audit snapshot are separate; the latest partial
export at the time contained 24,226 clips and 20.66 hours.

The experimental screen considered only unmatched segments with usable
word alignment and a supported flight clock. It looked for a unique
same-length reference excerpt with exactly two or three substitutions,
at least five matching words, no more than 30% substitutions, an intact
two-word prefix or suffix, and usable slots for all edits. Numbers and
negations are screened; this text-only pass does not establish whether an
edit changes a call sign or whether the hypothesized words were spoken.

| Screen | Candidates | Segment hours |
|---|---:|---:|
| Two substitutions | 4,664 | 5.23 |
| Three substitutions | 1,695 | 2.25 |
| Both, before deduplication | 6,359 | 7.48 |
| One longest candidate per mission/reference line | 5,650 | 6.70 |

These are opportunities, not accepted labels. Reference-line grouping
is not audio-level deduplication, cross-feed leakage checking, or a
substitute for export holdouts. Insertions, deletions and wholly missed
transmissions were out of scope. The script recomputes local anchors
from published text and uses saved clock pieces as a fallback, so it is
an exploratory screen, not a byte-for-byte replay of the matcher.

Reproduce with [the audit script](../audit_multiword_candidates.py) from
the project root after provisioning the frozen source catalog, reference
tables, and saved HGX receipts. It does not call HGX, start training,
or write to the run.

## Recommended next experiment

Do not replace the one-word run in progress. In a separate pilot, let HGX
choose keep, replace, or abstain for each of up to three prespecified,
aligned substitutions. Require unique time and wording evidence, keep
the existing sensitive-content rules and unchanged timestamps, and
version the policy and receipt fingerprint separately. Hold insertions,
deletions and resegmentation for separately aligned, audio-reviewed
experiments. Compare against raw Whisper and the current gate on fresh
blind-reviewed clean clips. Report edits that help, edits that hurt,
and acceptance and coverage separately; route cut and overlap defects
to clip repair, not prompt tuning.

Thousands of training hours would require new source coverage, not a
looser rule on this queue. Multitrack controller audio is a separate
source with different speakers, overlapping copies, and lower
availability of aligned ground truth. A scalable experiment should
stratify by loop and acoustic quality, use independent evidence for
pseudo-label acceptance, and reserve entire mission-time blocks across
reels and channels before fine-tuning.
