"""Full-text search over the corrected (HGX) transcripts of every mission recording.

    uv run python -B scripts/search_transcripts.py index    # (re)build runs/sg/transcripts.sqlite3
    uv run python -B scripts/search_transcripts.py serve    # http://127.0.0.1:8770/  (indexes first if needed)

Each hit shows the recording file with its cue time (file seconds) and mission GET where known.
GET comes from the matched transcript line, the segment's clock estimate, or the tape's validated
clock curve, in that order. Audio is cut from the archive with FFmpeg on request.
"""

import argparse
import gzip
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sqlite3
import subprocess
from threading import BoundedSemaphore
from urllib.parse import parse_qs, urlsplit

from build_dataset import NARA_RESULTS, nara_reports, replacement_originals
from snapshot_sources import ROOT, rows

RUN = ROOT / "runs" / "sg"
HGX = RUN / "hgx-drift"
CATALOG = ROOT / "inputs/sg_runs/sources.tsv"
DATABASE = RUN / "transcripts.sqlite3"
PAGE = Path(__file__).with_suffix(".html")
PAGE_SIZE = 100
MAX_AUDIO_S = 180
DECODERS = BoundedSemaphore(4)  # Concurrent FFmpeg cuts; the page may be served publicly.

SCHEMA = """
CREATE TABLE recordings (id INTEGER PRIMARY KEY, key TEXT, mission INTEGER, reel TEXT, feed TEXT,
    path TEXT, relpath TEXT, rate INTEGER, frames INTEGER, mix TEXT, stream INTEGER);
CREATE TABLE segments (id INTEGER PRIMARY KEY, recording INTEGER, seq INTEGER, start_s REAL,
    end_s REAL, get_s REAL, get_from TEXT, status TEXT, speaker TEXT, text TEXT, whisper TEXT);
CREATE INDEX segments_order ON segments (recording, seq);
CREATE VIRTUAL TABLE segments_fts USING fts5 (text, whisper, content='segments', content_rowid='id',
    tokenize="unicode61 tokenchars ''''");
"""


def published():
    """(mission, reel, feed, source, segments path, clock path, raw timing directory) per recording."""
    timings = {p.parts[-4:-1]: p for p in (RUN / "timings").glob("*/sources/*/*/*/source.json")}
    feeds = {r["key"]: r["feed"].replace("_", " ") for r in rows(CATALOG)}
    for report in sorted(HGX.glob("*/*/*/report.json")):
        mission, reel, identity = report.parts[-4:-1]
        key = f"sg{mission}/{reel}"
        timing = timings.get((f"sg{mission}", reel, identity))
        if key not in feeds or timing is None:
            continue
        source = json.loads(timing.read_bytes())["source"]
        yield mission, reel, feeds[key], source, report.parent, timing.parent
    if (NARA_RESULTS / "verification.json").is_file():
        for reel, timing, report, source, _ in nara_reports(NARA_RESULTS):
            yield "15", reel, "NARA", source, report.parent, timing.parent


def clock_pieces(path):
    if not path.is_file():
        return []
    return [p["knots"] for p in json.loads(path.read_bytes())["pieces"] if p.get("usable")]


def curve_get(pieces, seconds):
    """GET from a tape's validated clock curve; None outside every fitted piece."""
    for knots in pieces:
        if knots[0][0] <= seconds <= knots[-1][0]:
            for (t0, o0), (t1, o1) in zip(knots, knots[1:]):
                if t0 <= seconds <= t1:
                    offset = o0 if t1 == t0 else o0 + (o1 - o0) * (seconds - t0) / (t1 - t0)
                    return seconds + offset
            return seconds + knots[0][1]
    return None


def segment_get(segment, seconds, pieces):
    review = segment["review"]
    if review.get("get") is not None:
        return float(review["get"]), "transcript"
    if segment.get("clock_get") is not None:
        return float(segment["clock_get"]), "clock"
    estimate = curve_get(pieces, seconds)
    return (estimate, "curve") if estimate is not None else (None, None)


def build_index(database=DATABASE):
    temporary = database.with_suffix(".building")
    temporary.unlink(missing_ok=True)
    db = sqlite3.connect(temporary)
    db.executescript(SCHEMA)
    count = 0
    for number, (mission, reel, feed, source, folder, timing) in enumerate(published(), 1):
        rate = int(source["sample_rate"])
        origin = float(source.get("canonical_origin_s") or 0)
        recording = db.execute(
            "INSERT INTO recordings (key, mission, reel, feed, path, relpath, rate, frames, mix, stream)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (source["key"], int(mission), reel, feed, source["path"], source.get("relpath") or source["path"],
             rate, int(source["frames"]), source["mix"], int(source.get("stream") or 0))).lastrowid
        segments = [json.loads(line) for line in gzip.decompress((folder / "segments.jsonl.gz").read_bytes()).splitlines()]
        originals = replacement_originals(segments, timing)
        pieces = clock_pieces(folder / "clock.json")
        batch = []
        for seq, s in enumerate(segments):
            start, end = origin + s["sf"] / rate, origin + s["ef"] / rate
            get, get_from = segment_get(s, start, pieces)
            text = s["text"].strip()
            whisper = originals.get(s["id"], s["text"]).strip()
            batch.append((recording, seq, start, end, get, get_from, s["review"]["status"],
                          s["review"].get("speaker"), text, whisper if whisper != text else None))
        db.executemany("INSERT INTO segments (recording, seq, start_s, end_s, get_s, get_from, status,"
                       " speaker, text, whisper) VALUES (?,?,?,?,?,?,?,?,?,?)", batch)
        count += len(batch)
        if number % 100 == 0:
            print(f"{number:4d} recordings, {count:,} segments", flush=True)
    db.execute("INSERT INTO segments_fts (segments_fts) VALUES ('rebuild')")
    db.commit()
    db.close()
    temporary.replace(database)
    print(f"Wrote {database}: {number} recordings, {count:,} segments")


def fts_query(text):
    """Plain words are ANDed; "quoted phrases" stay phrases; a trailing * keeps prefix search."""
    terms = []
    for phrase, word in re.findall(r'"([^"]*)"|(\S+)', text):
        if phrase.strip():
            terms.append('"' + phrase.replace('"', "") + '"')
        elif word:
            prefix = word.endswith("*")
            word = re.sub(r"[^\w']", "", word)
            if word:
                terms.append(f'"{word}"' + ("*" if prefix else ""))
    return " ".join(terms)


def hms(seconds, hours_width=1):
    if seconds is None:
        return None
    sign = "-" if seconds < 0 else ""
    seconds = abs(seconds)
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{sign}{int(h):0{hours_width}d}:{int(m):02d}:{s:04.1f}"


def row_json(row):
    return {"id": row["id"], "mission": row["mission"], "reel": row["reel"], "feed": row["feed"],
            "file": row["relpath"], "path": row["path"], "cue": hms(row["start_s"], 2),
            "start": row["start_s"], "end": row["end_s"], "get": hms(row["get_s"], 3),
            "get_from": row["get_from"], "status": row["status"], "speaker": row["speaker"],
            "text": row["text"], "whisper": row["whisper"], "marked": row["marked"] if "marked" in row.keys() else None}


COLUMNS = ("s.id, s.start_s, s.end_s, s.get_s, s.get_from, s.status, s.speaker, s.text, s.whisper,"
           " r.mission, r.reel, r.feed, r.relpath, r.path")


class Search:
    def __init__(self, database):
        self.database = database

    def connect(self):
        db = sqlite3.connect(f"file:{self.database}?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        return db

    def missions(self):
        with self.connect() as db:
            return [{"mission": m, "recordings": r, "segments": s} for m, r, s in db.execute(
                "SELECT r.mission, COUNT(DISTINCT r.id), COUNT(s.id) FROM recordings r"
                " JOIN segments s ON s.recording = r.id GROUP BY r.mission ORDER BY r.mission")]

    def search(self, q, mission="", offset=0):
        match = fts_query(q)
        if not match:
            return {"total": 0, "items": []}
        where, params = "segments_fts MATCH ?", [match]
        if mission:
            where += " AND r.mission = ?"
            params.append(int(mission))
        joins = "FROM segments_fts f JOIN segments s ON s.id = f.rowid JOIN recordings r ON r.id = s.recording"
        with self.connect() as db:
            total = db.execute(f"SELECT COUNT(*) {joins} WHERE {where}", params).fetchone()[0]
            found = db.execute(
                f"SELECT {COLUMNS}, highlight(segments_fts, 0, char(2), char(3)) AS marked {joins}"
                f" WHERE {where} ORDER BY r.mission, COALESCE(s.get_s, 1e12), r.key, s.start_s"
                f" LIMIT ? OFFSET ?", params + [PAGE_SIZE, offset]).fetchall()
        return {"total": total, "items": [row_json(r) for r in found]}

    def context(self, segment_id, before=8, after=8):
        with self.connect() as db:
            here = db.execute("SELECT recording, seq FROM segments WHERE id = ?", (segment_id,)).fetchone()
            if here is None:
                return []
            found = db.execute(
                f"SELECT {COLUMNS} FROM segments s JOIN recordings r ON r.id = s.recording"
                " WHERE s.recording = ? AND s.seq BETWEEN ? AND ? ORDER BY s.seq",
                (here["recording"], here["seq"] - before, here["seq"] + after)).fetchall()
        return [row_json(r) for r in found]

    def audio(self, segment_id, pad):
        with self.connect() as db:
            row = db.execute("SELECT s.start_s, s.end_s, r.path, r.mix, r.stream FROM segments s"
                             " JOIN recordings r ON r.id = s.recording WHERE s.id = ?", (segment_id,)).fetchone()
        if row is None:
            return None
        start = max(0.0, row["start_s"] - pad)
        duration = min(MAX_AUDIO_S, row["end_s"] + pad - start)
        # Same mono mix Whisper heard: the first channel, or the mean of all channels.
        mono = ["-af", "pan=mono|c0=c0"] if row["mix"] == "single_channel" else ["-ac", "1"]
        command = ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
                   "-i", row["path"], "-map", f"0:a:{row['stream']}", *mono,
                   "-c:a", "pcm_s16le", "-f", "wav", "pipe:1"]
        if not DECODERS.acquire(timeout=30):
            raise OSError("Audio decoders are busy")
        try:
            result = subprocess.run(command, capture_output=True, timeout=120)
        finally:
            DECODERS.release()
        if result.returncode or not result.stdout:
            raise OSError(result.stderr.decode(errors="replace").strip() or "FFmpeg produced no audio")
        return result.stdout, start


class Handler(BaseHTTPRequestHandler):
    def reply(self, kind, body, status=HTTPStatus.OK, headers=()):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def json(self, value, status=HTTPStatus.OK):
        self.reply("application/json", json.dumps(value, ensure_ascii=False).encode(), status)

    def do_GET(self):
        url = urlsplit(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        search = self.server.search
        try:
            if url.path == "/":
                self.reply("text/html; charset=utf-8", PAGE.read_bytes())
            elif url.path == "/api/missions":
                self.json(search.missions())
            elif url.path == "/api/search":
                self.json(search.search(query.get("q", ""), query.get("mission", ""),
                                        max(0, int(query.get("offset", 0)))))
            elif url.path == "/api/context":
                self.json(search.context(int(query["id"])))
            elif url.path == "/audio":
                audio = search.audio(int(query["id"]), min(30.0, max(0.0, float(query.get("pad", 1)))))
                if audio is None:
                    self.json({"error": "Segment not found"}, HTTPStatus.NOT_FOUND)
                else:
                    self.reply("audio/wav", audio[0], headers=[("X-Audio-Start", f"{audio[1]:.3f}")])
            else:
                self.json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        except sqlite3.OperationalError as error:
            self.json({"error": f"Search could not run: {error}"}, HTTPStatus.BAD_REQUEST)
        except (KeyError, ValueError) as error:
            self.json({"error": f"Invalid request: {error}"}, HTTPStatus.BAD_REQUEST)
        except (OSError, subprocess.TimeoutExpired) as error:
            self.log_error("Audio failed: %s", error)
            self.json({"error": "Audio could not be read. Check the archive share."}, HTTPStatus.SERVICE_UNAVAILABLE)

    def log_message(self, fmt, *args):
        if not self.path.startswith(("/api/", "/audio")):
            super().log_message(fmt, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("index", "serve"))
    parser.add_argument("--database", type=Path, default=DATABASE)
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--host", default="127.0.0.1",
                        help="Address to listen on; 0.0.0.0 lets a reverse proxy on another machine connect")
    args = parser.parse_args()
    if args.command == "index" or not args.database.is_file():
        build_index(args.database)
    if args.command == "serve":
        with ThreadingHTTPServer((args.host, args.port), Handler) as server:
            server.search = Search(args.database)
            print(f"Transcript search at http://{args.host}:{server.server_port}/", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
