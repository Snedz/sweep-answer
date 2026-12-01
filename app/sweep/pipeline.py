"""One question in, one grounded value plus its page out. Every step shares one deadline."""
from __future__ import annotations

import os
import re
import time
import urllib.parse as up

from . import extract as X
from . import web as W

HINTS = {
    "phone": "contact contact-us support help call customer service locations",
    "email": "contact contact-us support press about team",
    "price": "pricing price prices plans shop store buy cost fees shipping tuition",
    "version": "release releases download downloads changelog news latest notes",
    "person": "about about-us team leadership management people company board staff who",
    "date": "news events dates schedule calendar deadline timeline history about faq rules",
    "year": "about history company story founded",
    "time": "hours contact visit opening location store",
    "measure": "specs specifications tech technical datasheet product products features",
    "number": "about facts statistics stats company overview",
    "percent": "facts statistics report results investors",
}
URL_RE = re.compile(r"https?://[^\s\"'<>)\]]+")


def _site(u: str) -> str:
    h = up.urlparse(u).netloc.lower()
    return h[4:] if h.startswith("www.") else h


def _rank_links(pg: W.Page, q: X.Q, k: int = 5, same_site=True) -> list[str]:
    hint = set(HINTS.get(q.kind, "").split())
    terms = set(q.terms)
    scored = []
    base = _site(pg.final_url or pg.url)
    for u, a in pg.links:
        if same_site and _site(u).split(".")[-2:] != base.split(".")[-2:]:
            continue
        if re.search(r"\.(jpg|jpeg|png|gif|svg|zip|mp4|mp3|webp|css|js)(\?|$)|/(login|signin|sign-in|register|cart|checkout)\b|/wiki/(Special|Talk|Template|Help|File|Category):|[?&]action=edit", u, re.I):
            continue
        words = set(X.tok(a + " " + up.unquote(up.urlparse(u).path).replace("/", " ").replace("-", " ").replace("_", " ")))
        s = 2.0 * len(words & terms) + 1.0 * len(words & hint)
        if s > 0:
            scored.append((s - 0.001 * len(u), u))
    scored.sort(reverse=True)
    return list(dict.fromkeys(u for _, u in scored))[:k]


def _passages(pages: list[W.Page], q: X.Q, top: int = 8):
    items = []   # (page_idx, text)
    for i, pg in enumerate(pages):
        pg.lines = [l for l in pg.lines if not re.match(r"^\s*(↑|\^|Retrieved \d)", l)]   # reference lists are noise
        for _, c in X.chunks(pg.lines):
            items.append((i, c))
        if pg.extra:
            for _, c in X.chunks(pg.extra, size=50, stride=40):
                items.append((i, c))
        if pg.title:
            items.append((i, "title: " + pg.title))
    if not items:
        return []
    sc = X.bm25(q.terms + [t for p in q.phrases for t in X.tok(p)], [t for _, t in items])
    out = []
    for (i, t), s in zip(items, sc):
        pg = pages[i]
        bonus = 1.0 + 0.15 * max(0, 3 - pg.rank) + (0.1 if pg.depth == 0 else 0)
        cands = X.candidates(q.kind, t, q) if q.kind != "text" else []
        if q.kind != "text":
            bonus *= 1.35 if cands else 0.6
        out.append((s * bonus, i, t, cands))
    # "label: value" fact lines (infoboxes, spec tables) whose label names the asked attribute rank first:
    # BM25 under-scores them because they repeat no question word but the one that matters.
    unq = re.sub(r'"[^"]*"', " ", q.text)
    ent = {_stem(w) for ph in re.findall(r"\b(?:[A-Z][\w.+-]*\s?){1,4}", unq[1:]) for w in X.tok(ph)}
    attr = {_stem(t) for t in q.terms} - ent or {_stem(t) for t in q.terms}
    top_s = max((o[0] for o in out), default=1.0) or 1.0
    for i, pg in enumerate(pages):
        facts = []
        allL = (pg.lines + pg.extra)[:4000]
        about = not ent or bool(ent & {_stem(w) for w in X.tok(pg.title)})
        for k, l in enumerate(allL):
            m = re.match(r"^\s*(?:footer: )?([^:]{1,40}):\s+(.{1,160})$", l)
            if m and {_stem(w) for w in X.tok(m.group(1))} & attr:
                if about:
                    facts.append(l)
                else:   # a list page (250 countries): keep only the fact block under the asked-about entity
                    ctx = " ".join(allL[max(0, k - 4):k + 1])
                    if ent <= {_stem(w) for w in X.tok(ctx)}:
                        facts.append(" / ".join(allL[max(0, k - 4):k + 1]) if len(facts) < 3 else l)
        if facts:
            t = "\n".join(facts[:8])
            cands = X.candidates(q.kind, t, q) if q.kind != "text" else []
            if q.kind == "text" or cands:
                out.append((top_s * 1.05 * (1.0 if pg.depth == 0 or pg.rank == 0 else 0.9), i, t, cands))
    out.sort(key=lambda x: -x[0])
    return out[:top]


_SUPER = re.compile(r"\b(?:what|which)\b.*\b(?:highest|tallest|largest|biggest|longest|deepest|oldest|smallest|most\s+\w+|first|fastest|busiest)\s+[a-z]+", re.I)


def _wants_name(question: str, q) -> bool:
    return q.kind == "text" and bool(_SUPER.search(question)) and not re.search(r"\bhow\b", question, re.I)


def _clean_answer(a: str, q: X.Q, text: str) -> str:
    a = a.strip().strip('"').strip()
    a = re.sub(r"^(?:the answer is|answer:)\s*", "", a, flags=re.I).strip(" .;")
    if q.kind == "year":
        y = re.findall(r"\b(1[5-9]\d\d|20\d\d)\b", a)
        if len(y) == 1 and a != y[0]:
            a = y[0]
    # the model dropped the thousands separators ("4210" for "4,210"): use the page's own spelling
    if re.fullmatch(r"[$€£]?\d{4,}(?:\.\d+)?", a):
        digits = re.sub(r"\D", "", a.split(".")[0])
        pat = r"(?<![\d,])" + r",?".join(digits) + r"(?![\d,])"
        m = re.search(pat, text)
        if m and "," in m.group(0):
            a = a.replace(a.lstrip("$€£").split(".")[0], m.group(0), 1)
    # ISO date the page also states in words ("2026-12-01" -> "December 1, 2026")
    iso = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", a)
    if iso and q.kind in ("date", "text"):
        mon = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
               "October", "November", "December"][int(iso.group(2)) - 1]
        d = str(int(iso.group(3)))
        m = (re.search(rf"\b{mon}\.?\s+{d}(?:st|nd|rd|th)?,?\s+{iso.group(1)}\b", text)
             or re.search(rf"\b{d}(?:st|nd|rd|th)?\s+{mon}\.?,?\s+{iso.group(1)}\b", text))
        if m:
            a = m.group(0)
    if q.kind in ("price", "number") and re.fullmatch(r"[$€£]?\d[\d,.]*", a):
        m = re.search(re.escape(a) + r"\s?(million|billion|trillion|thousand)(\s(?:dollars|euros|pounds|USD|EUR))?", text, re.I)
        if m:
            a = a + " " + m.group(1) + (m.group(2) or "")
    if q.kind == "measure" and re.fullmatch(r"\d[\d,.]*", a):
        m = re.search(re.escape(a) + r"\s?(" + X.UNITS + r")(?![A-Za-z])", text)
        if m:
            a = a + (" " if " " in m.group(0) else "") + m.group(1)
    return a


def _entity_links(pg: W.Page, q: X.Q, k: int = 3) -> list[str]:
    """Links whose anchor text names the thing the question is about ("A Light in the Attic", "Albert Einstein"):
    the detail page is the canonical source, so read it even when the listing already shows a value."""
    qtok = set(X.tok(q.text))
    out = []
    for u, a in pg.links:
        at = [t for t in X.tok(a) if len(t) > 1]
        if len(at) >= 2 and all(t in qtok for t in at):
            out.append((len(at), u))
    out.sort(key=lambda x: -x[0])
    return list(dict.fromkeys(u for _, u in out))[:k]


def _weak(ranked, q: X.Q) -> bool:
    """True when the best passages do not look like they hold the answer: no typed value, or most question words missing."""
    if not ranked or ranked[0][0] < 2.0:
        return True
    if q.kind != "text" and not any(c for _, _, _, c in ranked[:3]):
        return True
    qs = {_stem(t) for t in q.terms}
    best_cov = max(len({_stem(w) for w in X.tok(t)} & qs) / (len(qs) or 1) for _, _, t, _ in ranked[:3])
    return best_cov < 0.5


def _stem(w: str) -> str:
    return w[:4] if len(w) > 4 else w


def _deterministic(ranked, q: X.Q) -> tuple[str, int, float]:
    c = _det_cands(ranked, q)
    if not c:
        return "", -1, 0.0
    sc, cand, i, _ = c[0]
    return cand, i, round(min(0.6, 0.2 + 0.08 * sc), 2)


def _det_cands(ranked, q: X.Q) -> list:
    """Line-level typed extraction: candidates sitting in the line/cell that shares most words with the question."""
    if not ranked or q.kind == "text":
        return []
    qs = {_stem(t) for t in q.terms}
    import math
    all_lines = [l for _, _, t, _ in ranked[:6] for l in t.split("\n")]
    N = len(all_lines) or 1
    wt = {}
    for st in qs:
        df = sum(1 for l in all_lines if st in {_stem(w) for w in X.tok(l)})
        wt[st] = math.log(1 + N / (1 + df))
    unq = re.sub(r'"[^"]*"', " ", q.text)
    ent = {_stem(w) for ph in re.findall(r"\b(?:[A-Z][\w.+-]*\s?){1,4}", unq[1:]) for w in X.tok(ph)}
    if len(ent) < len(qs):          # the subject (a name) is all over its own page; the attribute word decides
        for st in ent & qs:
            wt[st] *= 0.3
    W_ = lambda ws: sum(wt.get(w, 0) for w in ws & qs)
    found = {}
    top = ranked[0][0] or 1.0
    for rank_i, (s, i, t, cands) in enumerate(ranked[:6]):
        if not cands:
            continue
        lines = t.split("\n")
        for li, line in enumerate(lines):
            lw = {_stem(w) for w in X.tok(line)}
            prev = {_stem(w) for w in X.tok(lines[li - 1])} if li else set()
            line_hit = W_(lw) + 0.3 * W_(prev)
            if line_hit == 0:
                continue
            for seg in re.split(r";\s|\s\|\s|\s—\s|(?<=[a-z0-9)])\.\s+(?=[A-Z])", line):
                sw = {_stem(w) for w in X.tok(seg)}
                segc = X.candidates(q.kind, seg, q)
                for c in segc:
                    if any(c != o and c in o for o in segc):
                        continue        # "1879" inside "March 14, 1879": keep the fuller value
                    cw = {_stem(w) for w in X.tok(c)}
                    seg_hit = W_(sw - cw)
                    sc = 0.5 * line_hit + 1.5 * seg_hit + 0.8 * (s / top) - 0.15 * rank_i
                    lab = re.match(r"^\s*([^:]{1,40}):\s", seg)
                    if lab and W_({_stem(w) for w in X.tok(lab.group(1))}) > 0:
                        sc += 4.0      # "Opened: 31 March 1889" -- the label names the attribute asked for
                    if q.kind == "date" and re.fullmatch(r"\d{4}", c):
                        sc -= 1.5      # a bare year is a weaker answer to "when" than a full date
                    pos = [m.start() for st in qs for m in re.finditer(re.escape(st), seg.lower())]
                    cp = seg.find(c)
                    if pos and cp >= 0:
                        sc -= min(2.0, min(abs(cp - x) for x in pos) / 60)
                    if q.kind in ("measure",) and not X.PATTERNS["measure"].fullmatch(c):
                        sc -= 1.0
                    if sc > found.get(c, (-1,))[0]:
                        found[c] = (sc, c, i, line[:200])
    return sorted(found.values(), key=lambda x: -x[0])


def answer(question: str, url: str | None = None, corpus: str | None = None, budget: float | None = None,
           llm=None, log=None) -> dict:
    t0 = time.time()
    budget = budget or float(os.environ.get("SWEEP_BUDGET_S", "24"))
    end = t0 + budget
    trace = {"steps": []}
    def note(*a):
        trace["steps"].append(f"{time.time() - t0:5.1f}s " + " ".join(map(str, a)))
    q = X.analyse(question)
    note("kind", q.kind, "terms", q.terms[:8])
    pages: list[W.Page] = []
    seeds = []
    if url:
        seeds.append(url)
    seeds += [u.rstrip(".,;") for u in URL_RE.findall(question)]
    if corpus:
        pages = _load_corpus(corpus)
        note("corpus pages", len(pages))
    elif seeds:
        pages = W.fetch_many(seeds, min(end - 14, time.time() + 7))
        for p in pages:
            p.depth, p.rank = 0, 0
        note("seed pages", [p.url for p in pages])
        ent = [u for p in pages for u in _entity_links(p, q) if u not in {x.url for x in pages}]
        if ent and end - time.time() > 12:
            new = W.fetch_many(ent[:3], min(end - 12, time.time() + 5))
            for p in new:
                p.depth, p.rank = 1, 0
            pages += new
            note("entity pages", [p.url for p in new])
    if not pages and not corpus:
        sq = re.sub(r"\s+", " ", URL_RE.sub("", question)).strip()
        hits = W.search(sq, time.time() + 5, keywords=(q.phrases[:2] + [t for t in q.terms if t not in " ".join(q.phrases).lower()])[:6])
        note("search", hits[:6])
        pages = W.fetch_many(hits[:6], min(end - 10, time.time() + 6))
        for p in pages:
            p.rank = hits.index(p.url) if p.url in hits else 5
    ranked = _passages(pages, q)
    weak = _weak(ranked, q)
    # navigate one (then two) hops when the start pages do not hold the answer
    hop = 0
    while weak and not corpus and pages and hop < 2 and end - time.time() > 9:
        hop += 1
        src = [p for p in pages if p.depth == hop - 1][:3] or pages[:1]
        nxt = []
        for p in src:
            nxt += _rank_links(p, q, k=4, same_site=bool(seeds))
        have = {p.url for p in pages}
        nxt = [u for u in dict.fromkeys(nxt) if u not in have][:6]
        if not nxt:
            break
        new = W.fetch_many(nxt, min(end - 7, time.time() + 6))
        for p in new:
            p.depth, p.rank = hop, 1 + hop
        note(f"hop{hop}", [p.url for p in new])
        pages += new
        ranked = _passages(pages, q)
        weak = _weak(ranked, q)
    if not ranked:
        note("no readable pages")
        return {"answer": "", "citations": [], "confidence": 0.0, "trace": trace}
    # excerpts for the model: best passages, max 3 per page, ~1600 words
    exc, used, words = [], {}, 0
    for s, i, t, _ in ranked:
        if used.get(i, 0) >= 3 or words > 1600:
            continue
        used[i] = used.get(i, 0) + 1
        words += len(t.split())
        exc.append((i, t))
    ans, page_i, conf = "", -1, 0.0
    det, det_i, det_conf = _deterministic(ranked, q)
    if llm is not None and end - time.time() > 3:
        try:
            dc = _det_cands(ranked, q)[:3]
            for _, _, i, line in dc:          # make sure the rule-picked lines are in front of the model
                if not any(line[:80] in t for _, t in exc):
                    exc.insert(0, (i, line))
            out = llm.pick(question, q.kind, [(pages[i].url, t) for i, t in exc[:9]])
            note("llm", out)
            if "answer" not in out:            # unparseable reply is not a refusal: let the rules answer
                raise ValueError("unparseable model reply")
            a = out.get("answer", "")
            if a and _wants_name(question, q) and re.match(r"^[\d.,\s]+", a) and end - time.time() > 4:
                # "highest mountain in X" answered with its height: ask once more for the name
                note("number for a which-thing question -> re-ask", a)
                out = llm.pick(question + " (Answer with the name, not a number or measurement.)", q.kind,
                               [(pages[i].url, t) for i, t in exc[:9]])
                note("llm", out)
                a = out.get("answer", "") if not re.match(r"^[\d.,\s]+", out.get("answer", "")) else ""
            src = out.get("source", 0)
            if a:
                order = ([exc[src - 1][0]] if 0 < src <= len(exc) else []) + [i for i, _ in exc] + list(range(len(pages)))
                for i in dict.fromkeys(order):
                    if X.grounded(a, pages[i].text):
                        ans, page_i = _clean_answer(a, q, pages[i].text), i
                        break
                if not ans:
                    note("llm answer not on any fetched page -> dropped", a)
                    # the model reformatted a value it did see ("1879-03-14" for "March 14, 1879"):
                    # take the typed value from its (grounded) quote, else the rule extractor's pick
                    quote = out.get("quote", "")
                    qi = next((i for i in dict.fromkeys(order) if quote and X.grounded(quote, pages[i].text)), None)
                    qc = X.candidates(q.kind, quote, q) if (qi is not None and q.kind != "text") else []
                    qc = [c for c in qc if not any(c != o and c in o for o in qc)]
                    if qc:
                        ans, page_i = _clean_answer(qc[0], q, pages[qi].text), qi
                        note("value from quote", ans)
                    elif det and det_conf >= float(os.environ.get("SWEEP_MIN_CONF", "0.3")):
                        ans, page_i = _clean_answer(det, q, pages[det_i].text), det_i
                        note("rule value after dropped llm answer", ans)
            if ans:
                conf = 0.55
                if det and X.norm(det) in X.norm(ans) or (ans and X.norm(ans) in X.norm(det or "#")):
                    conf += 0.2
                if q.kind != "text" and X.candidates(q.kind, ans, q):
                    conf += 0.1
                agree = sum(1 for p in pages if X.grounded(ans, p.text))
                conf += min(0.15, 0.05 * (agree - 1))
            elif not a:
                conf = 0.0   # model says the pages do not state it: refuse
        except Exception as e:  # never let the model sink the question
            note("llm error", repr(e)[:200])
            llm = None
    if llm is None and not ans and det:
        floor = float(os.environ.get("SWEEP_MIN_CONF", "0.3"))
        if det_conf >= floor:
            ans, page_i, conf = _clean_answer(det, q, pages[det_i].text), det_i, det_conf
            note("deterministic", ans, det_conf)
        else:
            note("deterministic below floor -> refuse", det, det_conf)
    if not ans:
        return {"answer": "", "citations": [], "confidence": 0.0, "trace": trace}
    pg = pages[page_i]
    cite = pg.cite if hasattr(pg, "cite") else pg.url
    note("done", ans, cite)
    return {"answer": ans, "citations": [cite], "confidence": round(min(conf, 0.99), 2), "trace": trace}


def _load_corpus(root: str) -> list[W.Page]:
    out = []
    for dp, _, fs in os.walk(root):
        for f in sorted(fs):
            p = os.path.join(dp, f)
            if not f.lower().endswith((".html", ".htm", ".pdf", ".txt", ".md")):
                continue
            try:
                if f.lower().endswith((".txt", ".md")):
                    pg = W.Page(url=p, lines=[l.strip() for l in open(p, encoding="utf-8", errors="ignore") if l.strip()])
                    pg.ok = bool(pg.lines)
                else:
                    pg = W.fetch(p)
                pg.cite = os.path.relpath(p, root)
                if pg.ok:
                    out.append(pg)
            except Exception:
                continue
            if len(out) >= 400:
                return out
    return out
