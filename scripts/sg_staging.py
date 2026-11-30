"""A single archive reader feeding bounded, transient SSD copies to the SG workers."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import shutil
import subprocess
import threading
import time
import uuid


BATCH = 6
CAPACITY = 24 * 1024**3
RESERVE = 64 * 1024**3
BLOCK = 8 * 1024**2
OWNER = "whisper-finetune SG staging v1\n"
OWNED_NAME = re.compile(r"sg-[0-9a-f]{32}\.(part|wav|mp3)\Z")


class Stopped(Exception):
    pass


class LocalRead:
    """Reader uses path. Store and session ledgers use the canonical Source's to_json."""
    def __init__(self, source, local_path):
        self.source = source
        self.path = str(local_path)

    def __getattr__(self, name):
        return getattr(self.source, name)


class Stage:
    def __init__(self, folder, stopped, capacity=CAPACITY, reserve=RESERVE):
        self.folder = Path(folder)
        self.stopped = stopped
        self.capacity = capacity
        self.reserve = reserve
        self.halt = threading.Event()
        self.condition = threading.Condition()
        self.count = self.used = 0

    def open(self):
        # Caller holds the SG queue lock until all producers and readers have exited.
        self.folder.mkdir(parents=True, exist_ok=True)
        marker = self.folder / ".sg-staging-owner"
        if not marker.exists():
            if any(self.folder.iterdir()):
                raise ValueError(f"Unmarked staging directory is occupied: {self.folder}")
            with marker.open("x", encoding="ascii") as output:
                output.write(OWNER)
        if marker.is_symlink() or marker.read_text(encoding="ascii") != OWNER:
            raise ValueError(f"Staging owner differs: {self.folder}")
        self.clean()
        print(f"SSD staging {self.folder}: one archive reader, {2*BATCH} slots, "
              f"{self.capacity/1024**3:g} GiB cap, {self.reserve/1024**3:g} GiB reserve", flush=True)

    def clean(self):
        for path in self.folder.iterdir():
            if OWNED_NAME.fullmatch(path.name) and path.is_file() and not path.is_symlink():
                path.unlink()

    def check_stop(self):
        if self.halt.is_set() or self.stopped():
            raise Stopped()

    def acquire(self, size):
        if size <= 0 or size > self.capacity:
            raise ValueError(f"Cannot stage {size} bytes within {self.capacity} byte cap")
        with self.condition:
            while True:
                self.check_stop()
                has_space = shutil.disk_usage(self.folder).free >= size + self.reserve
                if self.count < 2*BATCH and self.used + size <= self.capacity and has_space:
                    self.count += 1
                    self.used += size
                    return
                if not self.count and not has_space:
                    raise OSError("Insufficient staging space after free-space reserve")
                self.condition.wait(0.5)

    def release(self, size):
        with self.condition:
            self.used -= size
            self.count -= 1
            self.condition.notify()

    def copy(self, path, stat, expected):
        if path.suffix.lower() not in (".wav", ".mp3"):
            raise ValueError(f"Unsupported archive container: {path.suffix}")
        target = self.folder / ("sg-" + uuid.uuid4().hex + path.suffix.lower())
        partial = target.with_suffix(".part")
        digest = hashlib.sha256()
        size = 0
        start = time.monotonic()
        try:
            with path.open("rb") as src, partial.open("xb") as dst:
                while True:
                    self.check_stop()
                    block = src.read(BLOCK)
                    if not block:
                        break
                    size += len(block)
                    if size > stat.st_size:
                        raise ValueError("Archive grew while staging")
                    dst.write(block)
                    digest.update(block)
                dst.flush()
                os.fsync(dst.fileno())
            elapsed = time.monotonic() - start
            after = path.stat()
            sha = digest.hexdigest()
            if ((after.st_size, after.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns)
                    or size != stat.st_size or (expected and expected != sha)):
                raise ValueError("Archive stat or checksum changed during staging")
            local = hashlib.sha256()
            with partial.open("rb") as check:
                while block := check.read(BLOCK):
                    self.check_stop()
                    local.update(block)
            if local.hexdigest() != sha:
                raise ValueError("Staged SSD checksum differs from archive stream")
            partial.replace(target)
            return target, sha, elapsed
        finally:
            partial.unlink(missing_ok=True)


def already_complete(row, path, stat, expected, store, settings, settings_id, windows):
    from audio_sources import Source
    from mission_align import is_aligned
    from transcribe_run import plan

    if not expected:
        return False
    folder = store.settings_dir(settings_id) / "sources" / row["key"]
    for record in folder.glob("*/source.json"):
        saved = json.loads(record.read_bytes())
        s = Source.from_json(saved["source"])
        if (s.key == row["key"] and s.relpath == row["relative_path"] and Path(s.path) == path
                and s.size == stat.st_size and s.mtime_ns == stat.st_mtime_ns
                and s.sample_rate == int(row["sample_rate"]) and s.source_channels == int(row["channels"])
                and s.content_sha256 == expected and s.identity_id == record.parent.name
                and s.identity() == saved["identity"]):
            missing, present = plan(store, settings, [s], windows, verify=True, settings_id=settings_id)
            if present and not missing and all(is_aligned(receipt) for _, receipt in present):
                return True
    return False


@contextmanager
def staged_batches(stage, rows, windows, share, cache, store, settings, settings_id, failed):
    from run_sg import archive_path, describe_source

    ready = Queue()
    end = object()
    def produce():
        skipped = 0
        try:
            for row in rows:
                stage.check_stop()
                try:
                    path = archive_path(row, share)
                    stat = path.stat()
                    if stat.st_size != int(row["size"]):
                        raise ValueError("Inventory size differs from archive")
                    key = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"
                    expected = cache.values.get(key)
                    if already_complete(row, path, stat, expected, store, settings, settings_id, windows):
                        skipped += 1
                        continue
                    stage.acquire(stat.st_size)
                    local = None
                    try:
                        local, sha, elapsed = stage.copy(path, stat, expected)
                        source = describe_source(row, path, stat, cache, sha, local)
                        if not expected:
                            cache.values[key] = sha
                            cache.changed = True
                            cache.save()
                        print(f"Staged {source.key}: {stat.st_size} bytes in {elapsed:.2f} s "
                              f"({stat.st_size/max(elapsed,0.001)/1e6:.1f} MB/s); SSD SHA256 verified", flush=True)
                        ready.put(LocalRead(source, local))
                    except BaseException:
                        if local:
                            local.unlink(missing_ok=True)
                        stage.release(stat.st_size)
                        raise
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    failed.append(row["key"])
                    print(f"Staging failed for {row['key']}: {exc}", flush=True)
        except Stopped:
            pass
        finally:
            print(f"Staging skipped {skipped} receipt-verified selections", flush=True)
            ready.put(end)

    def batches():
        while True:
            item = ready.get()
            if item is end:
                break
            batch = [item]
            while len(batch) < BATCH:
                try:
                    item = ready.get_nowait()
                except Empty:
                    break
                if item is end:
                    break
                batch.append(item)
            try:
                yield batch
            finally:
                if not interrupted:
                    for source in batch:
                        Path(source.path).unlink(missing_ok=True)
                        stage.release(source.size)
            if item is end:
                break

    stage.halt.clear()
    interrupted = False
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="archive-reader") as executor:
        producer = executor.submit(produce)
        iterator = batches()
        try:
            yield iterator
        except BaseException:
            # The engine can leave preparation futures winding down after a fatal error.
            # Recover these owned files under the queue lock on the next process start.
            interrupted = True
            raise
        finally:
            stage.halt.set()
            iterator.close()
            try:
                producer.result()
            finally:
                # Remaining queued files and interrupted copies belong to this locked run.
                if not interrupted:
                    stage.clean()
