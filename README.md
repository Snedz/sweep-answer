# Sweep: cited web answers on AMD ROCm (AMD AI League, Match 4)

Ask a website a plain-language question. Sweep returns **one exact value** (a date, a price, a name, a version, a phone number) and **the page that proves it**. If no page it fetched states the answer, it returns an empty answer instead of guessing.

It started as the page reader inside our own deadline tracker, which re-reads hackathon and grant pages every day to answer "when does this close, in my time zone?". Match 4 asks for the same thing in general form, so the tracker and the entry now share one engine (`app/sweep/`).

## Contract (Match 4 harness; same shape as Match 3)

```bash
python3 /app/app.py --index                                         # optional warm-up: start the model server
python3 /app/app.py --query-id query_01 --query "question" [--url https://start.page] [--corpus DIR]
python3 /app/app.py --input /app/input/query_01.json                # {"query": ..., "url": ...}
```

Writes `/app/output/<query-id>_output.json`:
```json
{"answer": "38 hours", "citations": ["https://shop.example/products.html"], "confidence": 0.85}
```
A valid placeholder is written before any network access, so a crash or timeout still leaves parseable JSON. Nothing goes to stdout.

## How it works

1. **Understand.** The question is typed (year, date, price, percent, measure, number, person, phone, email, version, time, code), and its content words are weighted.
2. **Seed.** It uses the start URL (from `--url` or inside the question). Otherwise it runs keyless search: Wikipedia API plus Bing/DDG, with junk results dropped by term overlap.
3. **Read.** Pages (HTML and PDF) are fetched in parallel with hard timeouts. Tables become `label: value` rows, JSON-LD and `tel:`/`mailto:` links become facts, and nav and cookie banners are dropped. The footer is kept only as low-weight facts.
4. **Navigate.** When the start pages do not hold a typed candidate, same-site links are ranked by anchor and path overlap with the question plus type hints (e.g. *contact*, *pricing*, *releases*), for up to two hops.
5. **Rank.** BM25 over ~60-word passages, boosted when a passage holds a value of the asked type.
6. **Pick.** A resident **Qwen3-4B-Instruct-2507 on the AMD GPU** (bf16, loaded once by a unix-socket server) reads the top excerpts and returns strict JSON: `{answer, source, quote}`.
7. **Ground.** The answer must appear verbatim (modulo spacing and thousands separators) on a fetched page, or it is dropped. The cited page is the one that contains it. Confidence is computed from agreement between the model, the typed extractor and other pages, not generated.
8. **Fallback.** If the model is still loading or fails, a deterministic line-level typed extractor answers instead (IDF-weighted, label-aware: `Opened: 31 March 1889` beats a sentence that mentions 1887).

Every step shares one deadline (`SWEEP_BUDGET_S`, default 24 s, under the 30 s per-question limit).

## Build

`.github/workflows/image.yml` appends three layers (Python 3.14 deps into `/app/vendor`, weights in `/models/llm`, app) onto the **untouched mandated base** `rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0` with `crane`, so base layer digests stay identical. No secrets, no downloads at start-up, no port. `Dockerfile` is the equivalent reference build.

## Tests

```bash
python3 tests/eval.py tests/fixture_questions.json          # offline fake web (deterministic path)
python3 tests/eval.py tests/live_questions.json --live      # real web
SWEEP_MODEL_DIR=/models/llm python3 tests/eval.py tests/hard_questions.json --live --llm   # on the AMD notebook
```
The fixture site and question sets are adapted from abrsh43210/amd-league-mc4-web-public (MIT) and used as a cross-team benchmark.
