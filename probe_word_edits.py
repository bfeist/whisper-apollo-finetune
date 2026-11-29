"""Compare text-only correction decisions on selected Apollo 15 examples."""

import argparse
import csv
import difflib
import json
import os
import re
import sys
from pathlib import Path
from urllib.error import HTTPError


ROOT = Path(__file__).resolve().parent
APOLLO = ROOT.parent / "Apollo_15"
DATA = ROOT / "inputs" / "15"
# Deliberately chosen contrasts, including OCR, speech variants and partial text.
ANCHORS = (
    "579-AAA-00160", "578-AAA-00046", "556-AAA-00147", "564-AAA-00596",
    "571-AAA-00285", "563-AAA-00337", "552-AAA-00148", "547-AAA-00057",
    "577-AAA-00429", "578-AAA-00060", "540-AAA-00002", "540-AAA-00009",
)
OPTIONS = ["replace", "keep", "abstain"]
INSTRUCTION = (
    "You have no audio. The ASR is the utterance to preserve. The printed Apollo 15 "
    "row was typed from the mission and later OCR'd. Select replace only for a clear "
    "sound-alike spelling or terminology correction attested by the printed words. "
    "Keep plausible spoken variants, correct ASR and existing numeric formatting. "
    "Abstain on ambiguous identities or values, incomplete matches, different "
    "exchanges, or edits that would add or omit speech. Judge only the indicated "
    "difference. For an exact match select keep. Return one decision per id."
)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def tokens(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def examples(with_journal=False):
    anchors = {r["anchor_id"]: r for r in read_rows(DATA / "sg/sg_anchors.tsv")}
    events = {r["event_id"]: r for r in read_rows(DATA / "scraped_data/utterance_events.tsv")}
    journals = {}
    if with_journal:
        for source in ("afj", "alsj"):
            journals[source] = {r["block_key"]: r["text"] for r in
                                read_rows(DATA / f"scraped_data/journal_{source}.tsv")}
    items = []
    for key in ANCHORS:
        row = anchors[key]
        event = events[row["event_id"]]
        printed = event["printed_text"]
        asr = row["asr_text"]
        old, new = tokens(asr), tokens(printed)
        diffs = []
        for op, a, b, c, d in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
            if op != "equal":
                diffs.append({"asr_range": [a, b], "old": old[a:b], "candidate": new[c:d]})
        item = {"id": key, "asr": asr, "printed": printed, "differences": diffs}
        for source, readings in journals.items():
            reading = readings.get(event[f"{source}_key"])
            if reading:
                item[source] = reading
        items.append(item)
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["hgx", "strata"], default="hgx",
                        help="Inference backend (default: hgx)")
    parser.add_argument("--with-journal", action="store_true",
                        help="Show the linked mission journal as extra evidence for each decision")
    args = parser.parse_args()
    items = examples(args.with_journal)
    decision = {"type": "object", "properties": {
        "id": {"type": "string", "enum": list(ANCHORS)},
        "choice": {"type": "string", "enum": OPTIONS},
    }, "required": ["id", "choice"], "additionalProperties": False}
    schema = {"type": "json_schema", "json_schema": {"name": "word_edits", "strict": True,
              "schema": {"type": "object", "properties": {"decisions": {
                  "type": "array", "items": decision}}, "required": ["decisions"],
                  "additionalProperties": False}}}
    guide = INSTRUCTION
    if args.with_journal:
        guide += (" AFJ and ALSJ are corrected journal readings. They may span neighboring "
                  "turns and include editorial brackets. Use them as evidence when deciding "
                  "whether to apply the indicated printed substitution. Ignore capitalization.")
    prompt = guide + '\nReturn {"decisions":[{"id":"...","choice":"..."}]}.\n' + json.dumps(items)
    system = "Assess proposed edits to historical speech transcripts. Return JSON."
    if args.backend == "hgx":
        from hgx_edits import request_json
        result, model = request_json(prompt, schema, system)
        decisions = result["decisions"]
    else:
        # Retained for explicit reproduction of the original local-model experiment.
        sys.path[:0] = [str(APOLLO / "scripts" / "00_common"),
                        str(APOLLO / "scripts" / "sg-audio" / "02_sg-transcript")]
        from md_ai import probe, stream
        from md_common import load_env
        for key, value in load_env(ROOT / ".env").items():
            if key.startswith("STRATA_"):
                os.environ[key] = value
        model = probe(args.backend)
        try:
            content, stats = stream(args.backend, prompt, schema, system=system)
        except HTTPError as exc:
            if exc.code != 400:
                raise
            content, stats = stream(args.backend, prompt, schema, system=system, json_object=True)
        if stats["finish_reason"] != "stop":
            raise ValueError("Incomplete model response")
        decisions = json.loads(content)["decisions"]
    if sorted(r["id"] for r in decisions) != sorted(ANCHORS) or any(
        r["choice"] not in OPTIONS for r in decisions
    ):
        raise ValueError("Missing, duplicated or invalid model decisions")
    choices = {r["id"]: r["choice"] for r in decisions}
    print(json.dumps({"model": model, "backend": args.backend, "with_journal": args.with_journal, "examples": [
        {**item, "choice": choices[item["id"]]} for item in items]}, indent=2))


if __name__ == "__main__":
    main()
