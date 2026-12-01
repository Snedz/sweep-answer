#!/usr/bin/env python3
"""Fast checks with a scripted stand-in for the model: grounding, refusal, recovery, contract."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from sweep import pipeline as P, web as W  # noqa: E402

SITE = tempfile.mkdtemp()
Path(SITE, "a.html").write_text("<html><title>Einstein</title><body><h1>Albert Einstein</h1>"
    "<p>Born: March 14, 1879 in Ulm, Germany</p><p>In 1879, Albert Einstein was born in Ulm.</p></body></html>")

class Fake:
    def __init__(self, out): self.out = out
    def pick(self, q, kind, exc): return dict(self.out)

def run(out, q="When was Albert Einstein born?"):
    return P.answer(q, url=os.path.join(SITE, "a.html"), llm=Fake(out), budget=20)

fails = 0
def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(("OK " if ok else "XX ") + name, got if not ok else "")

check("grounded answer kept", run({"answer": "March 14, 1879", "source": 1, "quote": "Born: March 14, 1879"})["answer"], "March 14, 1879")
check("hallucinated answer dropped -> rule value", run({"answer": "April 1, 1880", "source": 1, "quote": "nothing"})["answer"], "March 14, 1879")
check("reformatted answer -> value from quote", run({"answer": "1879-03-14", "source": 1, "quote": "Born: March 14, 1879 in Ulm, Germany"})["answer"], "March 14, 1879")
check("model refusal respected", run({"answer": "", "source": 0, "quote": ""})["answer"], "")
check("citation is the page", run({"answer": "March 14, 1879", "source": 1, "quote": ""})["citations"], [os.path.join(SITE, "a.html")])
r = run({"answer": "Ulm", "source": 1, "quote": ""}, q="Where was Albert Einstein born?")
check("text answer grounded", r["answer"], "Ulm")
class Boom:
    def pick(self, *a): raise RuntimeError("gpu fell over")
check("model crash -> rule fallback", P.answer("When was Albert Einstein born?", url=os.path.join(SITE, "a.html"), llm=Boom(), budget=20)["answer"], "March 14, 1879")
Path(SITE, "m.html").write_text("<html><title>Ethiopia</title><body><p>The highest mountain in Ethiopia is Ras Dashen, at 4,550 metres.</p></body></html>")
class Seq:
    def __init__(self, *outs): self.outs = list(outs)
    def pick(self, q, kind, exc): return dict(self.outs.pop(0) if len(self.outs) > 1 else self.outs[0])
mq = "What is the highest mountain in Ethiopia?"
check("number for which-thing -> re-ask gets name",
      P.answer(mq, url=os.path.join(SITE, "m.html"), llm=Seq({"answer": "4,550 metres", "source": 1, "quote": ""},
               {"answer": "Ras Dashen", "source": 1, "quote": ""}), budget=20)["answer"], "Ras Dashen")
check("number again after re-ask -> no answer",
      P.answer(mq, url=os.path.join(SITE, "m.html"), llm=Fake({"answer": "4,550 metres", "source": 1, "quote": ""}), budget=20)["answer"], "")
from sweep.extract import analyse  # noqa: E402
check("page spelling restored", P._clean_answer("1234567", analyse("What was the population of Aldermoor?"), "Population (2020): 1,234,567 people"), "1,234,567")
check("page spelling + scale", P._clean_answer("4210", analyse("What was total revenue in fiscal 2025?"), "Total revenue was 4,210 million dollars"), "4,210 million dollars")
check("iso date -> page words", P._clean_answer("2026-12-01", analyse("When does the league end?"), "Runs until December 1, 2026."), "December 1, 2026")
check("unparseable model reply -> rule value", run({})["answer"], "March 14, 1879")
from sweep.llm import parse_json
check("truncated json salvaged", parse_json('{"answer": "March 14, 1879", "sour')["answer"], "March 14, 1879")
# contract: placeholder + silent stdout + odd spellings, no server
out = tempfile.mkdtemp()
env = dict(os.environ, SWEEP_NO_MODEL="1", SWEEP_WORK=tempfile.mkdtemp(), SWEEP_OUTPUT=out)
p = subprocess.run([sys.executable, str(ROOT / "app" / "app.py"), "--question", "When was Albert Einstein born?",
                    "--start-url", os.path.join(SITE, "a.html"), "--id", "query_03", "--unknown-flag", "x"],
                   capture_output=True, text=True, env=env, timeout=40)
check("stdout silent", p.stdout, "")
check("output file", json.loads(Path(out, "query_03_output.json").read_text())["answer"], "March 14, 1879")
subprocess.run(["pkill", "-f", str(ROOT / "app" / "sweep" / "server.py")], capture_output=True)
print("FAILED" if fails else "ALL OK", fails)
sys.exit(1 if fails else 0)
