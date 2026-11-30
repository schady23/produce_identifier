"""Read-only USDA reference retrieval, with bounded documents and retries."""

from collections import Counter
from dataclasses import dataclass
import hashlib
from html.parser import HTMLParser
from http.client import IncompleteRead
import math
import re
import time
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener


BASE = "https://www.ams.usda.gov/grades-standards/"
SOURCES = {
    "bell pepper": "sweet-peppers-grades-and-standards",
    "chili pepper": "peppers-other-sweet-peppers-grades-and-standards",
    "cucumber": "cucumber-grades-and-standards",
}
TOPICS = {
    "size": "size length diameter inches count",
    "color": "color designation percentage percent mixed colored",
    "condition": "condition firmness firm fresh damage scarring decay injury",
}
TRANSIENT_CODES = {408, 429, 500, 502, 503, 504}
MAX_BYTES = 256 * 1024
BLOCK_TAGS = {"div", "p", "li", "h2", "h3"}


class ReferenceError(RuntimeError):
    pass


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class Passage:
    id: str
    url: str
    text: str


class GradeParser(HTMLParser):
    """Extract visible paragraph/list blocks without copying HTML into a prompt."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks = []
        self.stack = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "noscript"}:
            self.hidden += 1
        if not self.hidden and tag in BLOCK_TAGS:
            self.flush()
            self.stack.append((tag, []))

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript"} and self.hidden:
            self.hidden -= 1
        if not self.hidden and self.stack and self.stack[-1][0] == tag:
            self.flush()
            self.stack.pop()

    def handle_data(self, data):
        if not self.hidden and self.stack:
            self.stack[-1][1].append(data)

    def flush(self):
        if self.stack:
            fragments = self.stack[-1][1]
            value = " ".join("".join(fragments).split())
            if value:
                self.blocks.append(value)
            fragments.clear()


def fancy_passages(html, url):
    parser = GradeParser()
    parser.feed(html)
    parser.close()
    inside_fancy = False
    excerpts = []
    for block in parser.blocks:
        if re.match(r"^U\.S\. Fancy (consists|shall consist)", block, re.I):
            inside_fancy = True
            excerpts.append(block)
        elif inside_fancy:
            if re.match(r"^U\.S\. (?:No\.|Extra)", block, re.I):
                break
            if re.match(r"^(?:[a-z]\.|Size|Color|Free from|Basic requirements)", block, re.I):
                excerpts.append(block)
    if not excerpts:
        raise ReferenceError("no U.S. Fancy passage found")
    return [Passage(f"fancy-{i}", url, value[:1200]) for i, value in enumerate(excerpts, 1)]


def sparse_vector(words, weights):
    return {token: (1 + math.log(count)) * weights.get(token, 1.0)
            for token, count in Counter(words).items()}


def rank_passages(passages, focus, k=3):
    """Rank sparse TF-IDF embeddings by cosine within the selected commodity."""
    documents = [re.findall(r"[a-z]+", p.text.lower()) for p in passages]
    frequency = Counter(token for words in documents for token in set(words))
    weights = {token: math.log((1 + len(documents)) / (1 + count)) + 1
               for token, count in frequency.items()}
    query = sparse_vector(TOPICS[focus].split(), weights)
    query_norm = math.hypot(*query.values())
    scored = []
    for passage, words in zip(passages, documents):
        vector = sparse_vector(words, weights)
        dot = sum(value * vector.get(token, 0.0) for token, value in query.items())
        if dot:
            scored.append((dot / (query_norm * math.hypot(*vector.values())), passage))
    scored.sort(key=lambda pair: (-pair[0], pair[1].id))
    return [passage for _, passage in scored[:k]]


class ReferenceTool:
    """A sequential, per-process HTTPS client with a source circuit breaker."""

    def __init__(self, *, transport=None):
        self.transport = transport or build_opener(NoRedirects()).open
        self.failures = 0
        self.reopen_at = 0.0
        self.cache = {}

    def fetch(self, category, trace):
        url = BASE + SOURCES[category]
        if category in self.cache:
            trace.append({"stage": "reference_cache", "url": url})
            return self.cache[category]
        if time.monotonic() < self.reopen_at:
            trace.append({"stage": "reference_circuit", "state": "open"})
            raise ReferenceError("reference circuit open")
        if self.reopen_at:
            trace.append({"stage": "reference_circuit", "state": "half_open"})
        attempts = 1 if self.reopen_at else 2
        for attempt in range(1, attempts + 1):
            start = time.monotonic()
            try:
                request = Request(url, headers={"User-Agent": "ProduceScannerPA3/1.0"})
                with self.transport(request, timeout=4) as response:
                    content = response.read(MAX_BYTES + 1)
                    if response.headers.get_content_type() != "text/html" or len(content) > MAX_BYTES:
                        raise ReferenceError("invalid reference media type or size")
                    charset = response.headers.get_content_charset() or "utf-8"
                    passages = fancy_passages(content.decode(charset, errors="replace"), url)
                    status = response.status
            except HTTPError as exc:
                exc.close()
                if exc.code not in TRANSIENT_CODES:
                    trace.append({"stage": "reference_http", "attempt": attempt, "status": exc.code})
                    raise ReferenceError(f"reference HTTP {exc.code}") from exc
                failure = f"HTTP {exc.code}"
            except (OSError, IncompleteRead) as exc:
                failure = type(getattr(exc, "reason", exc)).__name__
            except (ReferenceError, LookupError) as exc:
                trace.append({"stage": "reference_parse", "attempt": attempt, "error": str(exc)})
                raise ReferenceError("reference document could not be read") from exc
            else:
                self.failures, self.reopen_at = 0, 0.0
                self.cache[category] = passages
                trace.append({"stage": "reference_http", "attempt": attempt, "status": status,
                              "url": url, "body_sha256": hashlib.sha256(content).hexdigest(),
                              "passages": len(passages), "ms": round((time.monotonic() - start) * 1000)})
                return passages
            self.failures += 1
            trace.append({"stage": "reference_http", "attempt": attempt, "error": failure})
            if self.failures >= 2:
                self.reopen_at = time.monotonic() + 30.0
                trace.append({"stage": "reference_circuit", "state": "open", "cooldown_s": 30})
                break
            if attempt < attempts:
                trace.append({"stage": "reference_retry", "backoff_s": 0.25})
                time.sleep(0.25)
        raise ReferenceError("reference temporarily unavailable")
