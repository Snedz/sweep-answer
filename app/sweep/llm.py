"""The on-GPU model. Loaded once by the resident server; picks one exact value from ranked excerpts."""
from __future__ import annotations

import json
import os
import re
import threading

SYSTEM = ("You read web page excerpts and extract the single exact value that answers a question. "
          "You never use outside knowledge. You reply with one JSON object and nothing else.")

TEMPLATE = """Question: {q}
Expected answer type: {kind}

Excerpts:
{ctx}

Rules:
- "answer" is the shortest exact value that answers the question, copied from the excerpts: a number with its unit or currency ("192 GB", "$12.50"), a date as written, a full name, a version, an email, a phone number. Never a sentence.
- If several values appear, pick the one the question asks about (right product, right year, current not former, official not rumour).
- If no excerpt states the answer, set "answer" to "" and "source" to 0. Do not guess.
Reply as: {{"answer": "...", "source": <excerpt number>, "quote": "<short exact quote from that excerpt containing the answer>"}}"""


class LLM:
    def __init__(self, model_dir: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.model_dir = model_dir or os.environ.get("SWEEP_MODEL_DIR", "/models/llm")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" or os.environ.get("SWEEP_CPU_BF16") else torch.float32
        self.tok = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_dir, dtype=dtype).to(self.device).eval()
        self.lock = threading.Lock()
        self.ask("Question: ping\nExcerpts:\n[S1] x\nping: pong", max_new=4)   # warm kernels

    def ask(self, prompt: str, max_new: int = 96) -> str:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        try:
            ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                               enable_thinking=False, return_dict=True)
        except TypeError:
            ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids = {k: v.to(self.device) for k, v in ids.items()}
        with self.lock, self.torch.inference_mode():
            out = self.model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

    def pick(self, q: str, kind: str, excerpts: list[tuple[str, str]]) -> dict:
        ctx = "\n\n".join(f"[{i}] {url}\n{txt}" for i, (url, txt) in enumerate(excerpts, 1))
        raw = self.ask(TEMPLATE.format(q=q, kind=kind, ctx=ctx))
        return parse_json(raw)


def parse_json(raw: str) -> dict:
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        m2 = re.search(r'"answer"\s*:\s*"([^"]*)"', raw)       # truncated JSON: salvage the answer field
        return {"answer": m2.group(1).strip(), "source": 0, "quote": ""} if m2 else {}
    try:
        d = json.loads(m.group(0))
    except Exception:
        try:
            d = json.loads(re.sub(r",\s*}", "}", m.group(0).replace("'", '"')))
        except Exception:
            return {}
    try:
        d["source"] = int(re.sub(r"\D", "", str(d.get("source", 0))) or 0)
    except Exception:
        d["source"] = 0
    d["answer"] = str(d.get("answer") or "").strip()
    d["quote"] = str(d.get("quote") or "")
    return d
