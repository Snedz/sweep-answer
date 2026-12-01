"""Fetching, cleaning and searching. Everything here is time-boxed and never raises."""
from __future__ import annotations

import base64
import html as H
import io
import json
import re
import time
import urllib.parse as up
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field

import requests
from bs4 import BeautifulSoup

UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/130.0 Safari/537.36")
MAX_BYTES = 4_000_000
_S = requests.Session()
_S.headers.update({"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9",
                   "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8"})
# Wikimedia throttles spoofed browser agents from scripts; identify honestly there.
WIKI_HDR = {"User-Agent": "SweepAnswer/1.0 (AMD AI League Match 4 entry; github.com/Snedz) python-requests",
            "Accept": "application/json,text/html;q=0.9"}
_A = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=0)
_S.mount("http://", _A)
_S.mount("https://", _A)

DROP_TAGS = ["script", "style", "noscript", "svg", "template", "iframe", "form", "button", "select"]
NAV_TAGS = ["nav", "aside"]
COOKIE_RE = re.compile(r"cookie|consent|gdpr|onetrust|cc-banner|newsletter-popup", re.I)
BLOCK = {"p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "br",
         "dd", "dt", "td", "th", "table", "ul", "ol", "header", "footer", "main", "blockquote", "pre",
         "address", "figcaption", "caption", "summary", "details", "label"}


@dataclass
class Page:
    url: str
    final_url: str = ""
    title: str = ""
    lines: list[str] = field(default_factory=list)      # main readable text, one block per line
    extra: list[str] = field(default_factory=list)      # structured facts: json-ld, tel/mailto, meta, footer
    links: list[tuple[str, str]] = field(default_factory=list)  # (absolute url, anchor text)
    ok: bool = False
    depth: int = 0
    rank: int = 0                                       # 0 = start page / top search hit

    @property
    def text(self) -> str:
        return "\n".join(self.lines + self.extra)


def _flatten_jsonld(obj, prefix="", out=None, depth=0):
    out = [] if out is None else out
    if depth > 6 or len(out) > 200:
        return out
    if isinstance(obj, dict):
        typ = obj.get("@type")
        p = f"{typ}" if isinstance(typ, str) else prefix
        for k, v in obj.items():
            if k.startswith("@") and k != "@type":
                continue
            if isinstance(v, (dict, list)):
                _flatten_jsonld(v, f"{p} {k}".strip(), out, depth + 1)
            elif v not in (None, "") and k != "@type":
                out.append(f"{p} {k}: {v}".strip())
    elif isinstance(obj, list):
        for v in obj[:50]:
            _flatten_jsonld(v, prefix, out, depth + 1)
    return out


def _table_lines(table) -> list[str]:
    rows, header = [], None
    for tr in table.find_all("tr"):
        cells = [re.sub(r"\s+", " ", c.get_text(" ", strip=True)) for c in tr.find_all(["th", "td"])]
        cells = [c for c in cells if c]
        if not cells:
            continue
        if header is None and tr.find("th") and not tr.find("td") and len(cells) > 2:
            header = cells
            continue
        if header and len(header) == len(cells) and len(cells) > 2:
            rows.append(cells[0] + " — " + "; ".join(f"{h}: {c}" for h, c in zip(header[1:], cells[1:])))
        elif len(cells) == 2:
            rows.append(f"{cells[0]}: {cells[1]}")
        else:
            rows.append(" | ".join(cells))
    return rows


def parse_html(raw: str, url: str) -> Page:
    pg = Page(url=url)
    try:
        soup = BeautifulSoup(raw, "lxml")
    except Exception:
        soup = BeautifulSoup(raw, "html.parser")
    pg.title = re.sub(r"\s+", " ", soup.title.get_text(" ", strip=True)) if soup.title else ""
    # structured data first: it survives nav stripping and JS-heavy pages
    for s in soup.find_all("script", type=re.compile("ld\\+json", re.I)):
        try:
            pg.extra += _flatten_jsonld(json.loads(s.string or s.get_text() or "null"))
        except Exception:
            pass
    for m in soup.find_all("meta"):
        n = (m.get("name") or m.get("property") or "").lower()
        if n in ("description", "og:description", "og:title") and m.get("content"):
            pg.extra.append(f"{n}: {m['content'].strip()}")
    for a in soup.find_all("a", href=True):
        h = a["href"].strip()
        if h.lower().startswith("tel:"):
            pg.extra.append(f"phone ({a.get_text(' ', strip=True) or 'link'}): {up.unquote(h[4:])}")
        elif h.lower().startswith("mailto:"):
            pg.extra.append(f"email: {up.unquote(h[7:]).split('?')[0]}")
    # links (before we strip nav: navigation is how we find the next page)
    seen = {}
    for a in soup.find_all("a", href=True):
        h = a["href"].strip()
        if h.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        absu = up.urljoin(url, h).split("#")[0]
        if not absu.startswith("http"):
            continue
        opts = [a.get_text(" ", strip=True), a.get("title") or "", a.get("aria-label") or ""]
        txt = re.sub(r"\s+", " ", max(opts, key=len))[:120]
        if absu in seen:      # the same target linked twice (image + title): keep the richer anchor text
            if len(txt) > len(seen[absu][1]):
                pg.links[seen[absu][0]] = (absu, txt)
                seen[absu] = (seen[absu][0], txt)
            continue
        seen[absu] = (len(pg.links), txt)
        pg.links.append((absu, txt))
    for t in soup(DROP_TAGS):
        t.decompose()
    for t in soup.find_all(True):
        if t.attrs is None:
            continue
        ident = " ".join([t.get("id") or ""] + list(t.get("class") or []))
        if ident and COOKIE_RE.search(ident) and t.name not in ("body", "html", "main"):
            t.decompose()
    for t in soup(NAV_TAGS):
        t.decompose()
    for t in soup.find_all(attrs={"role": "navigation"}):
        t.decompose()
    for sup in soup.find_all("sup", class_=re.compile("reference")):
        sup.decompose()
    for ft in soup.find_all("footer"):
        txt = ft.get_text("\n", strip=True)
        pg.extra += ["footer: " + l for l in txt.splitlines() if l.strip()][:40]
        ft.decompose()
    for tb in soup.find_all("table"):
        tl = _table_lines(tb)
        tb.replace_with(soup.new_string("\n" + "\n".join(tl) + "\n"))
    for t in soup.find_all(BLOCK):
        t.insert_before("\n")
        t.insert_after("\n")
    body = soup.body or soup
    txt = H.unescape(body.get_text(" "))
    lines = []
    for l in txt.split("\n"):
        l = re.sub(r"[ \t\u00a0]+", " ", l).strip()
        if l and len(l) > 1:
            lines.append(l)
    pg.lines = lines[:4000]
    pg.ok = bool(pg.lines or pg.extra)
    return pg


def parse_pdf(data: bytes, url: str) -> Page:
    pg = Page(url=url)
    try:
        from pypdf import PdfReader
        rd = PdfReader(io.BytesIO(data))
        if rd.is_encrypted:
            try:
                rd.decrypt("")
            except Exception:
                return pg
        out = []
        for p in rd.pages[:40]:
            out += [re.sub(r"\s+", " ", l).strip() for l in (p.extract_text() or "").splitlines()]
        pg.lines = [l for l in out if l]
        pg.title = url.rsplit("/", 1)[-1]
        pg.ok = bool(pg.lines)
    except Exception:
        pass
    return pg


def fetch(url: str, timeout: float = 6.0) -> Page:
    if url.startswith("file://") or url.startswith("/"):
        path = url[7:] if url.startswith("file://") else url
        try:
            data = open(path, "rb").read()
        except Exception:
            return Page(url=url)
        return parse_pdf(data, url) if path.lower().endswith(".pdf") else parse_html(data.decode("utf-8", "ignore"), url)
    try:
        hdr = WIKI_HDR if re.search(r"\.(wikipedia|wikidata|wikimedia)\.org/", url) else None
        r = _S.get(url, timeout=(min(3.0, timeout), timeout), stream=True, allow_redirects=True, headers=hdr)
        data = b""
        t0 = time.time()
        for chunk in r.iter_content(65536):
            data += chunk
            if len(data) > MAX_BYTES or time.time() - t0 > timeout:
                break
        r.close()
        if r.status_code >= 400:
            # some sites redirect https -> http (or drop the slash) and then fail; retry the https / slash form once
            alt = None
            if r.url.startswith("http://") and url.startswith("https://"):
                alt = "https://" + r.url[7:]
            elif not url.endswith("/") and "?" not in url:
                alt = url + "/"
            if alt and alt != url and not getattr(fetch, "_retry", False):
                fetch._retry = True
                try:
                    pg = fetch(alt, timeout)
                finally:
                    fetch._retry = False
                pg.url = url
                return pg
            return Page(url=url)
        ctype = r.headers.get("content-type", "").lower()
        if "pdf" in ctype or data[:5] == b"%PDF-":
            pg = parse_pdf(data, url)
        else:
            enc = r.encoding if r.encoding and r.encoding.lower() != "iso-8859-1" else "utf-8"
            pg = parse_html(data.decode(enc, "ignore"), url)
        pg.final_url = r.url
        return pg
    except Exception:
        return Page(url=url)


def fetch_many(urls: list[str], deadline: float, per: float = 6.0) -> list[Page]:
    urls = list(dict.fromkeys(u for u in urls if u))
    if not urls:
        return []
    left = max(0.5, deadline - time.time())
    out = {}
    ex = ThreadPoolExecutor(max_workers=min(10, len(urls)))
    futs = {ex.submit(fetch, u, min(per, left)): u for u in urls}
    done, _ = wait(futs, timeout=left)
    for f in done:
        try:
            out[futs[f]] = f.result()
        except Exception:
            pass
    ex.shutdown(wait=False, cancel_futures=True)
    return [out[u] for u in urls if u in out and out[u].ok]


# ------------------------------------------------------------------ search (keyless)
import os
SEARCH_BASE = os.environ.get("SWEEP_SEARCH_BASE", "")
SNIP: dict[str, str] = {}   # result url -> title+snippet text, used to spot junk result lists   # tests only: point search at a local fake web


def _bing(q: str, timeout: float) -> list[str]:
    try:
        url = SEARCH_BASE + "/bing" if SEARCH_BASE else "https://www.bing.com/search"
        r = _S.get(url, params={"q": q, "setlang": "en", "cc": "US"}, timeout=timeout)
        res = []
        for m in re.finditer(r'<li class="b_algo"(.*?)</li>', r.text, re.S):
            a = re.search(r'<h2.*?<a[^>]*href="([^"]+)"', m.group(1), re.S)
            if not a:
                continue
            u = H.unescape(a.group(1))
            SNIP[u.split("#")[0]] = re.sub(r"<[^>]+>", " ", m.group(1))[:600]
            k = re.search(r"[?&]u=a1([^&]+)", u)
            if k:
                s = k.group(1)
                s += "=" * (-len(s) % 4)
                try:
                    u = base64.urlsafe_b64decode(s).decode("utf-8", "ignore")
                except Exception:
                    continue
            if u.startswith("http"):
                SNIP[u] = re.sub(r"<[^>]+>", " ", m.group(1))[:600]
                res.append(u)
        return res[:8]
    except Exception:
        return []


def _ddg(q: str, timeout: float) -> list[str]:
    try:
        if SEARCH_BASE:
            r = _S.get(SEARCH_BASE + "/ddg", params={"q": q}, timeout=timeout)
        else:
            r = _S.post("https://html.duckduckgo.com/html/", data={"q": q}, timeout=timeout)
        res = []
        for m in re.finditer(r'class="result__a"[^>]*href="([^"]+)"', r.text):
            u = H.unescape(m.group(1))
            if u.startswith("//"):
                u = "https:" + u
            k = re.search(r"uddg=([^&]+)", u)
            u = up.unquote(k.group(1)) if k else u
            if u.startswith("http"):
                res.append(u)
        return res[:8]
    except Exception:
        return []


def _wiki(q: str, timeout: float) -> list[str]:
    try:
        r = _S.get((SEARCH_BASE or "https://en.wikipedia.org") + "/w/api.php", timeout=timeout, headers=WIKI_HDR, params={
            "action": "query", "list": "search", "srsearch": q, "format": "json", "srlimit": 3})
        return ["https://en.wikipedia.org/wiki/" + up.quote(h["title"].replace(" ", "_"))
                for h in r.json()["query"]["search"]]
    except Exception:
        return []


def search(q: str, deadline: float, keywords: list[str] | None = None) -> list[str]:
    """Keyless search fan-out. Engines that serve junk to datacenter IPs are filtered by term overlap."""
    kw = " ".join(keywords) if keywords else q
    left = max(0.5, min(5.0, deadline - time.time()))
    ex = ThreadPoolExecutor(max_workers=4)
    fs = [ex.submit(_wiki, kw, left), ex.submit(_bing, q, left), ex.submit(_bing, kw, left), ex.submit(_ddg, q, left)]
    wait(fs, timeout=left + 0.3)
    lists = [f.result() if f.done() else [] for f in fs]
    ex.shutdown(wait=False, cancel_futures=True)
    stems = {w.lower()[:4] for w in re.findall(r"[A-Za-z0-9]+", kw) if len(w) > 2}
    def relevant(u):
        words = {w.lower()[:4] for w in re.findall(r"[A-Za-z0-9]+", up.unquote(u) + " " + SNIP.get(u, "")) if len(w) > 2}
        return len(words & stems) >= 1
    # an engine whose list shares no word with the query is serving junk (bot wall): drop that list
    lists = [L if j == 0 or any(relevant(u) for u in L) else [] for j, L in enumerate(lists)]
    out, seen = [], set()
    for i in range(8):
        for j, L in enumerate(lists):
            if i < len(L):
                u = L[i]
                key = u.rstrip("/")
                if key in seen or re.search(r"(youtube|facebook|instagram|tiktok|pinterest|linkedin|x)\.com/|/wiki/(Special|Talk|Template|Help|Wikipedia|File|Category):|[?&]action=edit", u):
                    continue
                seen.add(key)
                out.append(u)
    return out
