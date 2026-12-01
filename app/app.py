#!/usr/bin/env python3
"""AMD AI League Match 4 entry point: Sweep, cited web answers.

    python3 /app/app.py --index                                    # optional warm-up: start server, load model
    python3 /app/app.py --query-id query_01 --query "question" [--url https://start.page] [--corpus DIR]
    python3 /app/app.py --input /app/input/query_01.json           # {"query"/"question": ..., "url": ...}

Writes /app/output/<query-id>_output.json = {"answer": "...", "citations": ["https://..."], "confidence": 0.0-1.0}
A valid placeholder is written before any network access, so a crash or timeout still leaves parseable JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE / "vendor"))
T0 = time.time()
WORK = Path(os.environ.get("SWEEP_WORK", "/tmp/sweep"))
SOCK = WORK / "sock"
OUT = Path(os.environ.get("SWEEP_OUTPUT", "/app/output"))
BUDGET = float(os.environ.get("SWEEP_BUDGET_S", "24"))


def write(qid: str, res: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    body = {"answer": str(res.get("answer") or ""), "citations": list(res.get("citations") or []),
            "confidence": float(res.get("confidence") or 0.0)}
    tmp = OUT / f".{qid}.tmp"
    tmp.write_text(json.dumps(body, ensure_ascii=False))
    os.replace(tmp, OUT / f"{qid}_output.json")


def call(req: dict, timeout: float) -> dict:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(str(SOCK))
        s.sendall((json.dumps(req) + "\n").encode())
        buf = b""
        while not buf.endswith(b"\n"):
            c = s.recv(65536)
            if not c:
                break
            buf += c
        return json.loads(buf.decode() or "{}")
    finally:
        s.close()


def ping() -> dict:
    try:
        return call({"op": "ping"}, 2)
    except Exception:
        return {}


def ensure_server(wait_ready: float) -> bool:
    st = ping()
    if not st:
        WORK.mkdir(parents=True, exist_ok=True)
        lock = WORK / "server.started"
        if not lock.exists() or time.time() - lock.stat().st_mtime > 600:
            lock.write_text(str(time.time()))
            subprocess.Popen([sys.executable, str(HERE / "sweep" / "server.py")],
                             stdout=open(WORK / "server.out", "a"), stderr=subprocess.STDOUT,
                             start_new_session=True)
    end = time.time() + wait_ready
    while time.time() < end:
        st = ping()
        if st.get("ready"):
            return True
        time.sleep(0.25)
    return bool(ping().get("ready"))


def parse(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--query", "--question", "--q", "-q", "--prompt", "--request", dest="query")
    p.add_argument("--query-id", "--id", "--qid", "--query_id", "--request-id", "--task-id", dest="qid")
    p.add_argument("--url", "--start-url", "--start_url", "--website", "--site", "--start", dest="url")
    p.add_argument("--corpus", "--pages", dest="corpus")
    p.add_argument("--input", "--input-file", dest="input")
    p.add_argument("--output-dir", "--output", "--out", dest="outdir")
    p.add_argument("--index", nargs="?", const="", default=None)
    p.add_argument("--stdout", action="store_true")
    p.add_argument("rest", nargs="*")
    a, _unknown = p.parse_known_args(argv)
    if a.outdir:
        global OUT
        OUT = Path(a.outdir)
    if a.input:
        raw = Path(a.input).read_text()
        try:
            d = json.loads(raw)
        except ValueError:
            d = json.loads(raw.strip().splitlines()[0])   # JSONL: first request
        if isinstance(d, dict) and isinstance(d.get("queries") or d.get("requests"), list):
            d = (d.get("queries") or d.get("requests"))
        d = d[0] if isinstance(d, list) else d
        a.query = a.query or d.get("query") or d.get("question")
        a.url = a.url or d.get("url") or d.get("start_url")
        a.qid = a.qid or d.get("query_id") or d.get("id") or Path(a.input).stem
    import re as _re
    rest = list(a.rest)
    if not a.qid:   # an id-like positional (query_01, q3) is the id, the rest is the question
        ids = [r for r in rest if _re.fullmatch(r"(?:query|q|task|req)[_-]?\d+", r)]
        if ids:
            a.qid = ids[0]
            rest.remove(ids[0])
    if not a.url:
        urls = [r for r in rest if _re.match(r"https?://\S+$", r)]
        if urls:
            a.url = urls[0]
            rest.remove(urls[0])
    if not a.query and rest:
        a.query = " ".join(rest)
    return a


def main(argv=None) -> int:
    a = parse(argv if argv is not None else sys.argv[1:])
    if a.index is not None and not a.query:
        ensure_server(540)            # warm-up inside the startup budget
        return 0
    qid = a.qid or "query"
    write(qid, {})                    # placeholder first
    if not a.query:
        return 0
    res = None
    left = BUDGET - (time.time() - T0)
    if ensure_server(min(3.0, left - 15)):
        try:
            res = call({"op": "ask", "query": a.query, "url": a.url, "corpus": a.corpus,
                        "budget": BUDGET - (time.time() - T0) - 0.8}, BUDGET - (time.time() - T0) + 1)
        except Exception:
            res = None
    if res is None:                  # server not up (still loading): answer in-process without the model
        from sweep import pipeline
        res = pipeline.answer(a.query, url=a.url, corpus=a.corpus, budget=BUDGET - (time.time() - T0) - 0.5)
    write(qid, res)
    if a.stdout:
        print(json.dumps(res, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        sys.exit(0)
