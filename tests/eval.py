#!/usr/bin/env python3
"""Score the pipeline on a question file.

    python3 tests/eval.py tests/fixture_questions.json            # offline fake web, deterministic
    python3 tests/eval.py tests/live_questions.json --live         # real web
    SWEEP_MODEL_DIR=/models/llm python3 tests/eval.py ... --llm    # with the model (GPU on AMD, CPU elsewhere)
"""
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
args = sys.argv[1:]
qfile = args[0]
live = "--live" in args
use_llm = "--llm" in args
data = json.load(open(qfile))
QS = data["questions"] if isinstance(data, dict) else data
base = ""
if not live:
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    base = f"http://127.0.0.1:{port}"
    srv = subprocess.Popen([sys.executable, str(ROOT / "tests" / "fake_web.py"), str(port)])
    time.sleep(0.8)
    os.environ["SWEEP_SEARCH_BASE"] = base
from sweep import pipeline, extract as X  # noqa: E402
llm = None
if use_llm:
    from sweep.llm import LLM
    t = time.time(); llm = LLM(); print(f"model loaded {time.time()-t:.1f}s on {llm.device}", flush=True)
ok_a = ok_c = 0
rows = []
for i, q in enumerate(QS):
    text = q["question"].replace("{BASE}", base)
    url = (q.get("url") or "").replace("{BASE}", base) or None
    want = q["answer"] if isinstance(q["answer"], list) else [q["answer"]] + q.get("aliases", [])
    t = time.time()
    r = pipeline.answer(text, url=url, llm=llm, budget=float(os.environ.get("SWEEP_BUDGET_S", "24")))
    dt = time.time() - t
    got = r["answer"]
    if want == [""]:
        a_ok = got == ""
    else:
        a_ok = bool(got) and any(X.norm(w) == X.norm(got) or (len(X.norm(w)) > 2 and X.norm(w) in X.norm(got) and len(got) < 3 * len(w) + 6) for w in want if w)
    c_ok = True
    if "cite" in q:
        c_ok = (q["cite"] == "" and not r["citations"]) or (q["cite"] and any(c.endswith(q["cite"]) for c in r["citations"]))
    ok_a += a_ok
    ok_c += a_ok and c_ok
    rows.append({"q": text, "want": want, "got": got, "cite": r["citations"], "conf": r["confidence"], "s": round(dt, 1), "ok": a_ok and c_ok})
    print(f"{'OK ' if a_ok and c_ok else 'XX '} {dt:5.1f}s  {text[:70]!r:74} got={got!r} want={want[:2]} cite={r['citations'][:1]}", flush=True)
    if os.environ.get("TRACE"):
        print("    " + "\n    ".join(r["trace"]["steps"]))
n = len(QS)
print(f"\nanswer {ok_a}/{n}   answer+citation {ok_c}/{n}")
out = ROOT / "tests" / "results" / (Path(qfile).stem + ("-llm" if use_llm else "") + ("-live" if live else "") + ".json")
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps({"answer": ok_a, "both": ok_c, "n": n, "rows": rows}, indent=1))
if not live:
    srv.kill()
