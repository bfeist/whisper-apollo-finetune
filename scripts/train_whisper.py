"""Fine-tune distil-large-v3.5 on the historical-source export (single GPU).

Build the audio cache first:  uv run python -B scripts/audio_cache.py
Then train:                    uv run python -B scripts/train_whisper.py --name first

The test split is never read here. Checkpoints are selected on validation WER, computed
after Whisper's English text normalizer. Step 0 evaluates the stock checkpoint on the same
clips, normalizer and decoding settings, so it is the baseline for this run.
"""

import argparse
import json
from pathlib import Path
import sys

from huggingface_hub import hf_hub_download
import jiwer
import torch
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration,
                          WhisperProcessor, set_seed)
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
from transformers.trainer_callback import PrinterCallback, ProgressCallback

from audio_cache import DEFAULT_CACHE, CachedDataset
from snapshot_sources import ROOT
from train_dashboard import Dashboard, GpuGuard
from training_data import WhisperCollator

DATA = ROOT / "dataset/historical"


class SpacedCollator(WhisperCollator):
    """Whisper emits a leading space (" Roger" -> 'ĠRoger'); give targets the same form."""

    def __call__(self, examples):
        return super().__call__([{**e, "text": " " + e["text"].lstrip()} for e in examples])


class Subset:
    def __init__(self, dataset, n):
        self.dataset, self.n = dataset, min(n, len(dataset))

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return self.dataset[i]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="Run name under runs/train/")
    p.add_argument("--model", default="distil-whisper/distil-large-v3.5")
    p.add_argument("--data-dir", type=Path, default=DATA, help="Folder with train.jsonl and validation.jsonl")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--max-steps", type=int, default=-1, help="Overrides --epochs when positive")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--eval-steps", type=int, default=500)
    p.add_argument("--max-train", type=int, default=0, help="Use only the first N training clips (smoke tests)")
    p.add_argument("--max-eval", type=int, default=0, help="Use only the first N validation clips (smoke tests)")
    p.add_argument("--spec-augment", action="store_true", help="Enable SpecAugment time/feature masking")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-baseline", action="store_true")
    p.add_argument("--resume", action="store_true", help="Continue from the run's latest checkpoint")
    p.add_argument("--max-temp", type=int, default=83, help="Save and stop if the GPU stays at or above this (°C) for 10 s")
    p.add_argument("--hard-temp", type=int, default=88, help="Save and stop at the first reading at or above this (°C)")
    p.add_argument("--no-dashboard", action="store_true", help="Plain log lines (automatic when stdout is not a terminal)")
    args = p.parse_args()

    set_seed(args.seed)
    output = ROOT / "runs/train" / args.name
    output.mkdir(parents=True, exist_ok=True)
    dash = Dashboard(args.name, args.model, output / "train.log",
                     enabled=not args.no_dashboard and sys.stdout.isatty(),
                     info={"lr": args.lr, "batch": f"{args.batch_size}x{args.grad_accum}"})
    with dash:
        guard = GpuGuard(output / "gpu.csv", max_temp=args.max_temp, hard_temp=args.hard_temp, log=dash.log)
        dash.guard = guard
        try:
            run(args, output, dash, guard)
        finally:
            guard.close()


def run(args, output, dash, guard):
    dash.set_phase("loading model")
    processor = WhisperProcessor.from_pretrained(args.model)
    # Passing language/task to from_pretrained leaves the fast tokenizer's batch template at
    # <|startoftranscript|><|notimestamps|>; set_prefix_tokens rebuilds it to match generation.
    processor.tokenizer.set_prefix_tokens(language="en", task="transcribe", predict_timestamps=False)
    prefix = processor.tokenizer(["x", "y z"], padding=True).input_ids[0][:4]
    assert processor.tokenizer.convert_ids_to_tokens(prefix) == [
        "<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"], prefix
    model = WhisperForConditionalGeneration.from_pretrained(args.model)
    model.config.use_cache = False  # training; gradient checkpointing cannot use the KV cache
    model.generation_config.use_cache = True  # validation decoding
    model.generation_config.language = "en"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    if args.spec_augment:
        model.config.apply_spec_augment = True
        model.config.mask_time_prob = 0.05
        model.config.mask_feature_prob = 0.05

    train = CachedDataset(args.data_dir / "train.jsonl", args.cache_dir)
    validation = CachedDataset(args.data_dir / "validation.jsonl", args.cache_dir)
    if args.max_train:
        train = Subset(train, args.max_train)
    if args.max_eval:
        validation = Subset(validation, args.max_eval)
    collator = SpacedCollator(processor, processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>"))

    # distil-large-v3.5 lacks normalizer.json; use OpenAI's spelling map so WER matches standard Whisper scoring.
    spelling = json.loads(Path(hf_hub_download("openai/whisper-large-v3", "normalizer.json")).read_text(encoding="utf-8"))
    normalize = EnglishTextNormalizer(spelling)

    def compute_metrics(pred):
        ids = pred.label_ids.copy()
        ids[ids == -100] = processor.tokenizer.pad_token_id
        hyp = processor.batch_decode(pred.predictions, skip_special_tokens=True)
        ref = processor.batch_decode(ids, skip_special_tokens=True)
        pairs = [(normalize(r), normalize(h)) for r, h in zip(ref, hyp)]
        pairs = [(r, h) for r, h in pairs if r.strip()]
        out = jiwer.process_words([r for r, _ in pairs], [h for _, h in pairs])
        return {"wer": out.wer, "substitutions": out.substitutions, "deletions": out.deletions,
                "insertions": out.insertions, "ref_words": sum(len(r.split()) for r, _ in pairs)}

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="linear",
        warmup_steps=args.warmup_steps,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        weight_decay=0.01,
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch_fused",
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=225,
        generation_num_beams=1,
        logging_steps=25,
        report_to=["tensorboard"],
        disable_tqdm=True,  # the dashboard draws progress
        dataloader_num_workers=args.workers,
        dataloader_persistent_workers=args.workers > 0,
        remove_unused_columns=False,
        label_names=["labels"],
        seed=args.seed,
    )
    trainer = Seq2SeqTrainer(model=model, args=training_args, train_dataset=train, eval_dataset=validation,
                             data_collator=collator, compute_metrics=compute_metrics,
                             processing_class=processor.feature_extractor, callbacks=[dash, guard])
    trainer.remove_callback(PrinterCallback)  # raw log dicts would flood the log panel
    trainer.remove_callback(ProgressCallback)

    (output / "run_args.json").write_text(json.dumps({**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                                                      "train_clips": len(train), "validation_clips": len(validation)},
                                                     indent=2), encoding="utf-8")
    if not args.skip_baseline and not args.resume:
        dash.set_phase("baseline eval (stock checkpoint)")
        baseline = trainer.evaluate(metric_key_prefix="baseline")
        (output / "baseline.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")

    trainer.train(resume_from_checkpoint=True if args.resume else None)
    if guard.tripped:
        dash.set_phase(f"stopped by GPU guard at step {trainer.state.global_step}")
        dash.log(f"{guard.tripped}. Resume with --resume once the GPU is cool.", "bold red")
        return
    dash.set_phase("final eval (best checkpoint)")
    final = trainer.evaluate()
    (output / "best_validation.json").write_text(json.dumps(
        {**final, "best_checkpoint": trainer.state.best_model_checkpoint}, indent=2), encoding="utf-8")
    dash.set_phase("saving best model")
    trainer.save_model(str(output / "best"))
    processor.save_pretrained(str(output / "best"))
    dash.log(f"Best checkpoint: {trainer.state.best_model_checkpoint}", "bold green")
    dash.log("Peak GPU memory: %.1f GB" % (torch.cuda.max_memory_allocated() / 2**30))
    dash.set_phase("done")


if __name__ == "__main__":
    main()
