"""Prepare several exact MP3 clip ranges in a single decode pass."""

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import subprocess
from threading import Condition, Thread
from uuid import uuid4

import numpy as np


def pcm16(samples):
    if not np.isfinite(samples).all():
        raise ValueError("Audio contains non-finite samples")
    return np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()


@dataclass(eq=False)
class DecodeBatch:
    running: bool = True
    process: subprocess.Popen | None = None


class Mp3Cache:
    MAX_BATCH = 32
    MAX_DECODERS = 2
    MAX_RANGES = 96

    def __init__(self, directory):
        self.directory = Path(directory)
        self.ranges = OrderedDict()
        self.batches = set()
        self.changed = Condition()
        self.closed = False

    def preload(self, source, ranges):
        identity = source["identity_id"]
        with self.changed:
            if self.closed or len(self.batches) >= self.MAX_DECODERS:
                return
            keys = [(identity, start, end) for start, end in dict.fromkeys(ranges)][:self.MAX_BATCH]
            missing = []
            for key in keys:
                if key in self.ranges:
                    self.ranges.move_to_end(key)
                else:
                    missing.append(key)
            if not missing:
                return
            for key, (batch, path) in list(self.ranges.items()):
                if len(self.ranges) + len(missing) <= self.MAX_RANGES:
                    break
                if not batch.running:
                    path.unlink(missing_ok=True)
                    del self.ranges[key]
            batch = DecodeBatch()
            prefix = uuid4().hex
            files = {key: self.directory / f"{prefix}-{i}.pcm" for i, key in enumerate(missing)}
            self.ranges.update({key: (batch, path) for key, path in files.items()})
            self.batches.add(batch)
            Thread(target=self._decode, args=(source, batch, files), daemon=True).start()

    def read(self, source, bounds, start, end):
        key = (source["identity_id"], *bounds)
        channels = source["source_channels"]
        frame_bytes = 4 * channels
        offset = (start - bounds[0]) * frame_bytes
        size = (end - start) * frame_bytes
        with self.changed:
            entry = self.ranges.get(key)
            if entry is None:
                return None
            batch, path = entry
            while self.ranges.get(key) == entry and not self.closed:
                data = self._read_file(path, offset, size)
                if data is not None:
                    self.ranges.move_to_end(key)
                    break
                if not batch.running:
                    return None
                self.changed.wait(0.15)
            else:
                return None
        samples = np.frombuffer(data, dtype="<f4").reshape(-1, channels)
        mono = samples[:, 0] if source["mix"] == "single_channel" else samples.mean(axis=1)
        return pcm16(mono)

    @staticmethod
    def _read_file(path, offset, size):
        try:
            with path.open("rb") as handle:
                if handle.seek(0, 2) >= offset + size:
                    handle.seek(offset)
                    data = handle.read(size)
                    if len(data) == size:
                        return data
        except FileNotFoundError:
            pass
        return None

    def close(self):
        with self.changed:
            self.closed = True
            for batch in self.batches:
                if batch.process is not None and batch.process.poll() is None:
                    batch.process.kill()
            self.changed.notify_all()
            self.changed.wait_for(lambda: not self.batches, timeout=5)

    def _decode(self, source, batch, files):
        succeeded = False
        try:
            succeeded = self._write_ranges(source, batch, files)
        finally:
            with self.changed:
                batch.running = False
                if not succeeded:
                    for key, path in files.items():
                        del self.ranges[key]
                        path.unlink(missing_ok=True)
                self.batches.remove(batch)
                self.changed.notify_all()

    def _write_ranges(self, source, batch, files):
        path = source["path"]
        stream = source.get("stream", 0)
        command = ["ffmpeg", "-v", "error", "-nostdin", "-i", path]
        count = len(files)
        if count == 1:
            inputs = [f"[0:a:{stream}]"]
            filters = []
        else:
            inputs = [f"[in{i}]" for i in range(count)]
            filters = [f"[0:a:{stream}]asplit={count}{''.join(inputs)}"]
        filters.extend(f"{label}atrim=start_sample={start}:end_sample={end}[out{i}]"
                       for i, (label, (_, start, end)) in enumerate(zip(inputs, files)))
        command.extend(["-filter_complex", ";".join(filters)])
        for i, output in enumerate(files.values()):
            command.extend(["-map", f"[out{i}]", "-f", "f32le", "-c:a", "pcm_f32le",
                            "-flush_packets", "1", str(output)])
        try:
            if source.get("size") and Path(path).stat().st_size != source["size"]:
                return False
            with subprocess.Popen(command, stderr=subprocess.DEVNULL) as process:
                with self.changed:
                    batch.process = process
                    if self.closed:
                        process.kill()
                if process.wait():
                    return False
            frame_bytes = 4 * source["source_channels"]
            return all(output.stat().st_size == (end - start) * frame_bytes
                       for (_, start, end), output in files.items())
        except OSError:
            return False
