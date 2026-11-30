"""Full-screen rich dashboard for Seq2SeqTrainer runs.

Use as a context manager around evaluate()/train() and register it as a callback. Everything
written to stdout/stderr, Python warnings and transformers logging goes to the log panel and to
the run's train.log. Exits restore the terminal, so tracebacks print normally.
"""

from collections import deque
import io
import logging
import math
import os
import sys
import threading
import time

from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TaskProgressColumn, TextColumn, TimeRemainingColumn
from rich.table import Table
from rich.text import Text
import torch
from transformers import TrainerCallback
import transformers.utils.logging as hf_logging

try:
    import pynvml
    pynvml.nvmlInit()
    _NVML = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:  # Dashboard still works without NVML; GPU panel shows torch numbers only.
    _NVML = None

SPARK = "▁▂▃▄▅▆▇█"


def duration(seconds):
    if seconds is None or not math.isfinite(seconds):
        return "--"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def sparkline(values, width=40):
    values = list(values)[-width:]
    if not values:
        return ""
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1
    return "".join(SPARK[min(len(SPARK) - 1, int((v - lo) / span * len(SPARK)))] for v in values)


class LogBuffer:
    def __init__(self, path, maxlen=1000):
        self.lines = deque(maxlen=maxlen)
        self.file = open(path, "a", encoding="utf-8", buffering=1)

    def add(self, line, style=""):
        line = line.rstrip()
        if not line:
            return
        stamp = time.strftime("%H:%M:%S")
        self.lines.append((stamp, line, style))
        self.file.write(f"{stamp} {line}\n")


class _Stream(io.TextIOBase):
    """Line-buffered stand-in for stdout/stderr that feeds the log panel."""

    def __init__(self, buffer, style=""):
        self.buffer, self.style, self.pending = buffer, style, ""

    def write(self, text):
        self.pending += text.replace("\r", "\n")
        *lines, self.pending = self.pending.split("\n")
        for line in lines:
            self.buffer.add(line, self.style)
        return len(text)

    def flush(self):
        if self.pending:
            self.buffer.add(self.pending, self.style)
            self.pending = ""

    def isatty(self):
        return False


class _Handler(logging.Handler):
    STYLES = {logging.WARNING: "yellow", logging.ERROR: "red", logging.CRITICAL: "bold red"}

    def __init__(self, buffer):
        super().__init__()
        self.buffer = buffer

    def emit(self, record):
        msg = self.format(record)
        for line in msg.splitlines():
            self.buffer.add(line, self.STYLES.get(record.levelno, "dim"))


class _LogView:
    def __init__(self, buffer):
        self.buffer = buffer

    def __rich_console__(self, console, options):
        rows = max(1, (options.height or 12) - 2)
        text = Text(no_wrap=True, overflow="ellipsis")
        lines = list(self.buffer.lines)[-rows:]
        for i, (stamp, line, style) in enumerate(lines):
            text.append(stamp + " ", style="dim cyan")
            text.append(line, style=style)
            if i < len(lines) - 1:
                text.append("\n")
        yield Panel(text, title="Logs", border_style="blue", height=options.height)


class GpuGuard(TrainerCallback):
    """Sample the GPU every second into a synced CSV and stop training cleanly if it runs hot.

    A trip at ``max_temp`` sustained for ``sustain`` seconds, or any reading at ``hard_temp``,
    asks the Trainer to save a checkpoint and stop after the current optimizer step.
    """

    FIELDS = "time,temp_c,power_w,fan_pct,util_pct,mem_gb,sm_mhz,clock_events"

    def __init__(self, csv_path, *, max_temp=83, hard_temp=88, sustain=10, log=print):
        self.max_temp, self.hard_temp, self.sustain, self.log = max_temp, hard_temp, sustain, log
        self.csv = open(csv_path, "a", encoding="utf-8")
        if self.csv.tell() == 0:
            self.csv.write(self.FIELDS + "\n")
        self.peak_temp = self.peak_power = 0
        self.last = {}
        self.tripped = None
        self.lost = False
        self._hot_since = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="gpu-guard")
        if _NVML is None:
            raise RuntimeError("GPU guard needs NVML (pip install nvidia-ml-py)")
        self._thread.start()

    def _sample(self):
        temp = pynvml.nvmlDeviceGetTemperature(_NVML, 0)
        power = pynvml.nvmlDeviceGetPowerUsage(_NVML) / 1000
        try:
            events = pynvml.nvmlDeviceGetCurrentClocksEventReasons(_NVML)
        except Exception:
            events = pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(_NVML)
        return {"temp": temp, "power": power, "fan": pynvml.nvmlDeviceGetFanSpeed(_NVML),
                "util": pynvml.nvmlDeviceGetUtilizationRates(_NVML).gpu,
                "mem": pynvml.nvmlDeviceGetMemoryInfo(_NVML).used / 2**30,
                "sm": pynvml.nvmlDeviceGetClockInfo(_NVML, pynvml.NVML_CLOCK_SM), "events": events}

    def _run(self):
        while not self._stop.wait(1.0):
            try:
                s = self._sample()
            except Exception as error:  # The driver lost the device; nothing on the GPU can be saved.
                if not self.lost:
                    self.lost = True
                    self.tripped = self.tripped or f"GPU stopped responding: {error}"
                    self.log(f"GPU GUARD: {self.tripped}", "bold red")
                continue
            self.last = s
            self.peak_temp, self.peak_power = max(self.peak_temp, s["temp"]), max(self.peak_power, s["power"])
            self.csv.write(f"{time.strftime('%H:%M:%S')},{s['temp']},{s['power']:.0f},{s['fan']},{s['util']},"
                           f"{s['mem']:.1f},{s['sm']},{s['events']:#x}\n")
            self.csv.flush()
            os.fsync(self.csv.fileno())
            now = time.time()
            if s["temp"] >= self.max_temp:
                self._hot_since = self._hot_since or now
            else:
                self._hot_since = None
            if not self.tripped and (s["temp"] >= self.hard_temp or (
                    self._hot_since and now - self._hot_since >= self.sustain)):
                self.tripped = f"GPU at {s['temp']}°C (limit {self.max_temp}°C for {self.sustain}s, hard {self.hard_temp}°C)"
                self.log(f"GPU GUARD: {self.tripped}; saving and stopping after this step", "bold red")

    def status(self):
        if self.tripped:
            return Text(f"TRIPPED: {self.tripped}", style="bold red")
        return Text(f"ok  peak {self.peak_temp}°C / {self.peak_power:.0f} W  (stop ≥{self.max_temp}°C)", style="green")

    def on_step_end(self, args, state, control, **kwargs):
        if self.tripped:
            control.should_training_stop = True
            control.should_save = not self.lost

    def close(self):
        self._stop.set()
        self._thread.join(timeout=3)
        self.csv.close()


class Dashboard(TrainerCallback):
    def __init__(self, run_name, model_name, log_path, *, enabled=True, info=None):
        self.run_name, self.model_name, self.info = run_name, model_name, info or {}
        self.enabled = enabled
        self.logs = LogBuffer(log_path)
        self.console = Console(file=sys.__stdout__)
        self.phase = "starting"
        self.started = time.time()

        self.max_steps = None
        self.step = 0
        self.epoch = 0.0
        self.num_epochs = None
        self.eval_steps = None
        self.samples_per_step = None
        self.losses = deque(maxlen=400)
        self.last = {}  # latest training log values
        self.step_deltas = deque(maxlen=50)
        self.last_step_time = None
        self.interrupted = False  # an eval/save happened since the last step; skip that delta
        self.evals = []  # dicts: step, epoch, wer, loss, sub, del, ins, runtime, label
        self.eval_runtime = None
        self.training_done = False
        self._gpu, self._gpu_time = {}, 0
        self.guard = None  # set to a GpuGuard to show its status

        self.progress = Progress(TextColumn("[bold]{task.description:<10}"), BarColumn(bar_width=None),
                                 MofNCompleteColumn(), TaskProgressColumn(), TimeRemainingColumn(),
                                 expand=True)
        self.train_task = self.progress.add_task("train", total=None)
        self.eval_task = None

    # ---- context manager: terminal and log capture ----
    def __enter__(self):
        self._saved = sys.stdout, sys.stderr
        handler = _Handler(self.logs)
        handler.setFormatter(logging.Formatter("%(name)s: %(message)s"))
        self._handler = handler
        hf_logging.set_verbosity_info()
        hf_logging.disable_default_handler()
        self._hf = logging.getLogger("transformers")
        self._hf.addHandler(handler)
        logging.captureWarnings(True)
        logging.getLogger("py.warnings").addHandler(handler)
        if self.enabled:
            sys.stdout = _Stream(self.logs)
            sys.stderr = _Stream(self.logs, "yellow")
            self.live = Live(console=self.console, screen=True, auto_refresh=True, refresh_per_second=2,
                             get_renderable=self.render, redirect_stdout=False, redirect_stderr=False)
            self.live.start()
        else:  # Plain mode: mirror the log buffer to the real stderr.
            self._mirror = logging.StreamHandler(sys.__stderr__)
            self._hf.addHandler(self._mirror)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.enabled:
            self.live.stop()
            for stream in (sys.stdout, sys.stderr):
                stream.flush()
            sys.stdout, sys.stderr = self._saved
            self.console.print(self.render_evals())
            tail = list(self.logs.lines)[-15:]
            if exc_type is not None and tail:
                self.console.print("[bold]Last log lines:[/]")
                for stamp, line, style in tail:
                    self.console.print(f"[dim cyan]{stamp}[/] {line}", style=style, markup=False, highlight=False)
        self._hf.removeHandler(self._handler)
        if not self.enabled:
            self._hf.removeHandler(self._mirror)
        logging.getLogger("py.warnings").removeHandler(self._handler)
        hf_logging.enable_default_handler()
        self.logs.file.close()
        return False

    def log(self, message, style=""):
        self.logs.add(message, style)
        if not self.enabled:
            print(message, file=sys.__stderr__, flush=True)

    def set_phase(self, phase):
        self.phase = phase
        self.log(f"── {phase}", "bold magenta")

    # ---- trainer callbacks ----
    def on_train_begin(self, args, state, control, **kwargs):
        self.max_steps = state.max_steps
        self.num_epochs = state.num_train_epochs
        self.eval_steps = args.eval_steps
        self.samples_per_step = args.per_device_train_batch_size * args.gradient_accumulation_steps
        self.progress.update(self.train_task, total=state.max_steps, completed=state.global_step)
        self.last_step_time = time.time()
        self.set_phase("training")

    def on_step_end(self, args, state, control, **kwargs):
        now = time.time()
        if self.last_step_time is not None and not self.interrupted:
            self.step_deltas.append(now - self.last_step_time)
        self.last_step_time, self.interrupted = now, False
        self.step, self.epoch = state.global_step, state.epoch or 0.0
        self.progress.update(self.train_task, completed=state.global_step)

    def on_prediction_step(self, args, state, control, **kwargs):
        if self.eval_task is None:
            loader = kwargs.get("eval_dataloader")
            total = len(loader) if loader is not None else None
            self.eval_task = self.progress.add_task("validate", total=total)
            if self.phase == "training":
                self.phase = f"evaluating @ step {state.global_step}"
        self.progress.advance(self.eval_task)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if self.eval_task is not None:
            self.progress.remove_task(self.eval_task)
            self.eval_task = None
        self.interrupted = True
        metrics = metrics or {}
        prefix = next((k[:-4] for k in metrics if k.endswith("_wer")), None)
        if prefix is None:
            return
        get = lambda name: metrics.get(f"{prefix}_{name}")
        row = {"label": "stock" if prefix == "baseline" else ("final" if self.training_done else ""),
               "step": state.global_step, "epoch": state.epoch or 0.0, "wer": get("wer"), "loss": get("loss"),
               "sub": get("substitutions"), "del": get("deletions"), "ins": get("insertions"),
               "words": get("ref_words"), "runtime": get("runtime")}
        self.evals.append(row)
        if row["runtime"]:
            self.eval_runtime = row["runtime"]
        self.log(f"eval step {row['step']}: WER {row['wer']:.2%} loss {row['loss']:.4f} "
                 f"({duration(row['runtime'])})", "bold green")
        if self.phase.startswith("evaluating"):
            self.phase = "training"

    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = logs or {}
        if "loss" in logs:
            self.losses.append(logs["loss"])
            self.last.update({k: logs[k] for k in ("loss", "learning_rate", "grad_norm") if k in logs})
            self.logs.file.write(f"{time.strftime('%H:%M:%S')} step {state.global_step} {logs}\n")
            if not self.enabled:
                print(f"step {state.global_step}/{state.max_steps} {logs}", file=sys.__stderr__, flush=True)

    def on_save(self, args, state, control, **kwargs):
        self.interrupted = True
        self.log(f"saved checkpoint-{state.global_step}", "cyan")

    def on_train_end(self, args, state, control, **kwargs):
        self.training_done = True
        self.step = state.global_step

    # ---- derived numbers ----
    def step_time(self):
        return sum(self.step_deltas) / len(self.step_deltas) if self.step_deltas else None

    def eta(self):
        """Remaining optimizer steps plus the remaining scheduled validation passes."""
        if not self.max_steps or self.step_time() is None:
            return None
        remaining = self.max_steps - self.step
        evals_left = 1  # final evaluate() after loading the best checkpoint
        if self.eval_steps:
            evals_left += self.max_steps // self.eval_steps - self.step // self.eval_steps
        return remaining * self.step_time() + evals_left * (self.eval_runtime or 0)

    def gpu(self):
        if time.time() - self._gpu_time > 1:
            g = {"alloc": torch.cuda.memory_allocated() / 2**30, "peak": torch.cuda.max_memory_allocated() / 2**30}
            if _NVML is not None:
                try:
                    mem = pynvml.nvmlDeviceGetMemoryInfo(_NVML)
                    g.update(util=pynvml.nvmlDeviceGetUtilizationRates(_NVML).gpu,
                             used=mem.used / 2**30, total=mem.total / 2**30,
                             temp=pynvml.nvmlDeviceGetTemperature(_NVML, 0),
                             power=pynvml.nvmlDeviceGetPowerUsage(_NVML) / 1000,
                             limit=pynvml.nvmlDeviceGetEnforcedPowerLimit(_NVML) / 1000)
                except Exception:
                    pass
            self._gpu, self._gpu_time = g, time.time()
        return self._gpu

    # ---- rendering ----
    def render_header(self):
        t = Text()
        t.append(f" {self.run_name} ", style="bold white on blue")
        t.append(f"  {self.model_name}  ", style="bold")
        t.append(f"phase: {self.phase}", style="magenta")
        t.append(f"   elapsed {duration(time.time() - self.started)}", style="dim")
        for k, v in self.info.items():
            t.append(f"   {k}: {v}", style="dim")
        return Panel(t, border_style="blue")

    def render_progress(self):
        eta = self.eta()
        finish = time.strftime("%a %H:%M", time.localtime(time.time() + eta)) if eta else "--"
        line = Text.assemble(("ETA incl. evals ", "dim"), (duration(eta), "bold"), ("   finishes ", "dim"),
                             (finish, "bold"), ("   epoch ", "dim"),
                             (f"{self.epoch:.2f}/{self.num_epochs or '--'}", "bold"))
        return Panel(Group(self.progress, line), title="Progress", border_style="green")

    def render_stats(self):
        t = Table.grid(padding=(0, 2))
        t.add_column(style="dim")
        t.add_column()
        st = self.step_time()
        loss = self.last.get("loss")
        avg = sum(list(self.losses)[-20:]) / len(list(self.losses)[-20:]) if self.losses else None
        t.add_row("step", f"{self.step}/{self.max_steps or '--'}")
        t.add_row("loss", f"{loss:.4f}  (avg20 {avg:.4f})" if loss is not None else "--")
        t.add_row("trend", Text(sparkline(self.losses), style="green"))
        t.add_row("lr", f"{self.last['learning_rate']:.2e}" if "learning_rate" in self.last else "--")
        t.add_row("grad norm", f"{self.last['grad_norm']:.3f}" if "grad_norm" in self.last else "--")
        t.add_row("speed", f"{1 / st:.2f} steps/s  {self.samples_per_step / st:.1f} clips/s" if st else "--")
        t.add_row("step time", f"{st:.2f}s" if st else "--")
        return Panel(t, title="Training", border_style="cyan")

    def render_gpu(self):
        g = self.gpu()
        t = Table.grid(padding=(0, 2))
        t.add_column(style="dim")
        t.add_column()
        if "util" in g:
            t.add_row("util", Text(f"{g['util']:>3d}% " + "█" * (g["util"] // 5), style="green"))
            t.add_row("vram", f"{g['used']:.1f}/{g['total']:.1f} GB")
        t.add_row("torch", f"{g['alloc']:.1f} GB  (peak {g['peak']:.1f})")
        if "temp" in g:
            t.add_row("temp", Text(f"{g['temp']}°C", style="red" if g["temp"] >= 83 else ""))
            t.add_row("power", f"{g['power']:.0f}/{g['limit']:.0f} W")
        if self.guard is not None:
            t.add_row("guard", self.guard.status())
        return Panel(t, title="GPU", border_style="cyan")

    def render_evals(self):
        t = Table(expand=True, box=None, header_style="bold")
        for col in ("", "step", "epoch", "WER", "Δ stock", "loss", "sub", "del", "ins", "time"):
            t.add_column(col, justify="right")
        scored = [e for e in self.evals if e["label"] != "stock" and e["wer"] is not None]
        best = min(scored, key=lambda e: e["wer"]) if scored else None
        stock = next((e for e in self.evals if e["label"] == "stock"), None)
        for e in self.evals[-12:]:
            delta = f"{e['wer'] - stock['wer']:+.2%}" if stock and e is not stock else ""
            mark = "★ best" if e is best else e["label"]
            t.add_row(mark, str(e["step"]), f"{e['epoch']:.2f}", f"{e['wer']:.2%}", delta,
                      f"{e['loss']:.4f}" if e["loss"] is not None else "--",
                      *(str(int(e[k])) if e[k] is not None else "--" for k in ("sub", "del", "ins")),
                      duration(e["runtime"]), style="bold green" if e is best else "")
        if not self.evals:
            t.add_row("", "waiting for first validation pass…", *[""] * 8)
        return Panel(t, title="Validation (normalized WER)", border_style="yellow")

    def render(self):
        layout = Layout()
        layout.split_column(
            Layout(self.render_header(), name="header", size=3),
            Layout(self.render_progress(), name="progress", size=4 if self.eval_task is None else 5),
            Layout(name="middle", size=9),
            Layout(self.render_evals(), name="evals", size=min(len(self.evals), 12) + 4),
            Layout(_LogView(self.logs), name="logs", ratio=1),
        )
        layout["middle"].split_row(Layout(self.render_stats(), ratio=3), Layout(self.render_gpu(), ratio=2))
        return layout
