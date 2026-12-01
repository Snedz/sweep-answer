"""Resident server: loads the model onto the GPU once, then answers questions over a unix socket."""
from __future__ import annotations

import json
import os
import socketserver
import sys
import threading
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "vendor"))   # pip deps layer; base-image packages win
from sweep import pipeline  # noqa: E402

WORK = Path(os.environ.get("SWEEP_WORK", "/tmp/sweep"))
SOCK = WORK / "sock"
LOG = WORK / "server.log"
STATE = {"llm": None, "ready": False, "error": None}


def log(*a):
    with open(LOG, "a") as f:
        f.write(time.strftime("%H:%M:%S ") + " ".join(map(str, a)) + "\n")


class H(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            req = json.loads(self.rfile.readline().decode("utf-8") or "{}")
            op = req.get("op")
            if op == "ping":
                res = {"ok": True, "ready": STATE["ready"], "error": STATE["error"]}
            elif op == "ask":
                res = pipeline.answer(req["query"], url=req.get("url"), corpus=req.get("corpus"),
                                      budget=req.get("budget"), llm=STATE["llm"])
            else:
                res = {"ok": False}
        except Exception:
            res = {"answer": "", "citations": [], "confidence": 0.0, "error": traceback.format_exc()[-800:]}
        self.wfile.write((json.dumps(res) + "\n").encode("utf-8"))


class S(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def load():
    if os.environ.get("SWEEP_NO_MODEL") == "1":
        STATE["ready"] = True
        return
    try:
        from sweep.llm import LLM
        t = time.time()
        STATE["llm"] = LLM()
        log("model loaded on", STATE["llm"].device, f"{time.time() - t:.1f}s")
    except Exception as e:
        STATE["error"] = repr(e)[:300]
        log("model load failed; deterministic fallback", traceback.format_exc()[-1500:])
    STATE["ready"] = True


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    if SOCK.exists():
        SOCK.unlink()
    srv = S(str(SOCK), H)
    os.chmod(SOCK, 0o777)
    threading.Thread(target=load, daemon=True).start()
    log("listening", SOCK)
    srv.serve_forever()


if __name__ == "__main__":
    main()
