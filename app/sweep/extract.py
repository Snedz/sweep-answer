"""Question typing, passage ranking and typed candidate extraction. Pure Python, deterministic."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

STOP = set("""a an the of in on at to for from by with and or is are was were be been being do does did
what which who whom whose when where why how much many long tall big old is it its this that these those
please tell me find give show according page site website official current currently latest exactly
value number list name i you we they he she my your our their as into about there than then can could
would should will shall may might must has have had per vs""".split())

MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
UNITS = (r"(?:%|percent|GB|GiB|TB|MB|kB|KB|Gbps|Mbps|GB/s|TB/s|MHz|GHz|Hz|W|kW|MW|V|mAh|Wh|kWh|mm|cm|km|m|in(?:ch(?:es)?)?|ft|feet|"
         r"kg|g|lb|lbs|oz|°C|°F|C|F|hours?|hrs?|minutes?|mins?|seconds?|s|days?|weeks?|months?|years?|"
         r"cores?|threads?|pts|points|TFLOPS|PFLOPS|FLOPS|tokens?|people|employees|stores|users|seats|pages|km/h|mph|L|ml|litres?|liters?)")
CURRENCY = r"(?:US\$|C\$|CA\$|A\$|\$|€|£|¥|₹|USD|EUR|GBP|CAD|JPY|INR)"

PATTERNS = {
    "price": re.compile(rf"{CURRENCY}\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:million|billion|[kKmMbB]))?|\d[\d,]*(?:\.\d+)?\s?(?:(?:million|billion|thousand)\s)?(?:USD|EUR|GBP|CAD|dollars|euros)"),
    "percent": re.compile(r"-?\d+(?:\.\d+)?\s?(?:%|percent)"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "phone": re.compile(r"(?:\+\d{1,3}[\s.-]?)?(?:\(\d{1,4}\)[\s.-]?)?\d{2,4}[\s.-]\d{2,4}(?:[\s.-]\d{2,5}){0,2}"),
    "version": re.compile(r"\bv?\d+\.\d+(?:\.\d+){0,2}(?:[-.]?(?:rc|beta|alpha|b|a)\d*)?\b"),
    "date": re.compile(rf"\b(?:\d{{1,2}}\s{MONTH},?\s\d{{4}}|{MONTH}\s\d{{1,2}}(?:st|nd|rd|th)?,?\s\d{{4}}|\d{{4}}-\d{{2}}-\d{{2}}|{MONTH}\s\d{{4}}|\d{{1,2}}/\d{{1,2}}/\d{{2,4}})\b"),
    "year": re.compile(r"\b(?:1[5-9]\d\d|20\d\d)\b"),
    "time": re.compile(r"\b\d{1,2}(?::\d{2})?\s?(?:[AaPp]\.?[Mm]\.?)(?:\s?(?:-|–|to)\s?\d{1,2}(?::\d{2})?\s?(?:[AaPp]\.?[Mm]\.?))?(?:\s?(?:ET|EST|EDT|PT|PST|PDT|UTC|GMT|CET|AoE))?|\b\d{1,2}:\d{2}\s?(?:UTC|GMT|ET|PT|CET|AoE)\b"),
    "measure": re.compile(rf"\b\d[\d,]*(?:\.\d+)?\s?{UNITS}(?![A-Za-z])"),
    "number": re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?:\s?(?:million|billion|trillion|thousand))?(?![\w])"),
    "code": re.compile(r"\b(?=[A-Z0-9-]*\d)(?=[A-Z0-9-]*[A-Z])[A-Z0-9][A-Z0-9-]{2,20}\b"),
    "person": re.compile(r"\b(?:Dr\.|Mr\.|Ms\.|Mrs\.|Prof\.)?[ ]?[A-Z][a-zà-ÿ'’-]+(?:[ ](?:[A-Z]\.|van|von|de|da|del|la|le|bin|al)?[ ]?[A-Z][a-zà-ÿ'’-]+){1,3}\b"),
}


@dataclass
class Q:
    text: str
    kind: str
    terms: list[str]
    phrases: list[str]      # capitalised / quoted entities in the question
    want_unit: str = ""


def analyse(q: str) -> Q:
    ql = q.lower()
    kind = "text"
    rules = [
        ("email", r"\be-?mail\b"),
        ("phone", r"\b(phone|telephone|call|hotline|fax|contact number)\b"),
        ("price", r"\b(price|cost|costs|fee|fees|how much (?:is|does|do|are)|pricing|msrp|charge|salary|revenue|funding|valuation|raised|prize|budget)\b"),
        ("percent", r"\b(percent|percentage|%|rate|share of)\b"),
        ("version", r"\b(version|release|v\d)\b"),
        ("time", r"\b(what time|opening hours|open hours|hours of operation|closing time|opens at|closes at|what hour)\b"),
        ("year", r"\b(what year|which year|in what year|year (?:was|did|of))\b"),
        ("date", r"\b(when|what date|which date|deadline|due date|date of|released on|founded on|born on)\b"),
        ("measure", r"\b(how (?:tall|high|long|wide|heavy|far|fast|big)|weight|height|length|width|capacity|memory|storage|battery|power|tdp|speed|bandwidth|size|temperature|resolution|range|duration)\b"),
        ("number", r"\b(how many|number of|count|population|total|amount|age|how old|rank|score|seats)\b"),
        ("person", r"\b(who|ceo|cto|cfo|founder|president|director|author|chair|head of|manager|named|owner|leader|minister|mayor|inventor)\b"),
        ("code", r"\b(model number|part number|sku|code|id|identifier|ticker|symbol)\b"),
    ]
    for k, pat in rules:
        if re.search(pat, ql):
            kind = k
            break
    if re.search(r"\bhow many (hours|minutes|seconds|days|weeks|months|years|points|pts|gb|tb|mb|watts|km|miles|kg|pounds|calories)\b", ql):
        kind = "measure"
    if kind == "date" and re.search(r"\bwhat year|which year\b", ql):
        kind = "year"
    terms = [t for t in re.findall(r"[a-z0-9][a-z0-9.+-]*", ql) if t not in STOP and len(t) > 1]
    phrases = re.findall(r'"([^"]+)"', q) + re.findall(r"\b(?:[A-Z][\w.+-]*\s?){1,4}", q[1:])
    phrases = [p.strip() for p in phrases if len(p.strip()) > 2]
    return Q(q, kind, terms, phrases)


def tok(s: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9][a-z0-9.+-]*", s.lower()) if t not in STOP]


def chunks(lines: list[str], size: int = 60, stride: int = 40) -> list[tuple[int, str]]:
    """Group lines into ~size-word windows; returns (start_line, text)."""
    out, buf, n, start = [], [], 0, 0
    i = 0
    while i < len(lines):
        buf.append(lines[i])
        n += len(lines[i].split())
        if n >= size:
            out.append((start, "\n".join(buf)))
            # overlap: restart from a line ~stride words in
            acc, j = 0, start
            while j <= i and acc < stride:
                acc += len(lines[j].split())
                j += 1
            start = max(j, start + 1)
            i = start
            buf, n = [], 0
            continue
        i += 1
    if buf:
        out.append((start, "\n".join(buf)))
    return out


def bm25(query_terms: list[str], docs: list[str], k1=1.4, b=0.7) -> list[float]:
    toks = [tok(d) for d in docs]
    N = len(toks) or 1
    avg = sum(map(len, toks)) / N or 1
    df = Counter()
    for t in toks:
        df.update(set(t))
    qs = list(dict.fromkeys(query_terms))
    out = []
    for t in toks:
        tf = Counter(t)
        s = 0.0
        for q in qs:
            if q in tf:
                idf = math.log(1 + (N - df[q] + 0.5) / (df[q] + 0.5))
                s += idf * tf[q] * (k1 + 1) / (tf[q] + k1 * (1 - b + b * len(t) / avg))
        cov = sum(1 for q in qs if q in tf) / (len(qs) or 1)
        out.append(s * (0.6 + 0.8 * cov))
    return out


def candidates(kind: str, text: str, q: Q) -> list[str]:
    kinds = {"year": ["year"], "date": ["date", "year"], "measure": ["measure", "number"],
             "number": ["number", "measure"], "price": ["price"], "text": []}.get(kind, [kind])
    out = []
    qnums = set(re.findall(r"\d[\d,.]*", q.text))
    for k in kinds:
        for m in PATTERNS[k].finditer(text):
            v = m.group(0).strip(" ,;")
            if not v:
                continue
            if re.fullmatch(r"\d[\d,.]*", v) and v in qnums:
                continue           # never echo a number from the question
            if k == "phone" and len(re.sub(r"\D", "", v)) < 7:
                continue
            if k == "person" and any(w.lower() in STOP for w in v.split()[:1]):
                continue
            out.append(v)
    return list(dict.fromkeys(out))


def norm(s: str) -> str:
    s = s.lower().replace("\u2009", " ").replace("\u00a0", " ")
    s = re.sub(r"[\u2010-\u2015]", "-", s)
    return re.sub(r"\s+", " ", s).strip(" .,;:")


def grounded(ans: str, text: str) -> bool:
    if not ans:
        return False
    a, t = norm(ans), norm(text)
    if a in t:
        return True
    # tolerate thousands separators / unit spacing differences
    a2, t2 = re.sub(r"[,\s]", "", a), re.sub(r"[,\s]", "", t)
    return len(a2) >= 2 and a2 in t2
