"""Tokenising helpers shared by the embedder, the keyword index and the answer engine."""

from __future__ import annotations

import re

# Word boundaries inside an identifier: retry|With, HTTP|Server, v|2. Only ASCII case is
# examined, so accented and non-Latin words ("facturación") stay whole.
_BOUNDARY = re.compile(
    r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])"
)
_IDENTIFIER = re.compile(r"[^\W\d]\w*")  # a letter or underscore, then any word characters
_NUMBER = re.compile(r"(?<![^\W\d])\d+")  # digits that do not continue an identifier
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'(\[])")
_LIST_ITEM = re.compile(r"(?:[-*+]|\d+[.)])\s+")
_TABLE_RULE = re.compile(r"^\|[\s:|-]+\|?$")

STOPWORDS = frozenset(
    """
    a an and are as at be been but by can could did do does for from had has have how i if in
    into is it its me my of on or our should so than that the their them then there these they
    this to up was we were what when where which who why will with would you your about after
    again all also any because before being between both during each few more most other some
    such only own same too very just get got
    """.split()
)

# Spanish function words, dropped from the terms a query searches for. They are kept out of
# STOPWORDS on purpose: the hashing embedder uses STOPWORDS to build document vectors, and
# changing it would make every existing index disagree with new queries. Words that also
# carry meaning in English code are left out: "es" (Elasticsearch), "no", "sin" (the math
# function), "algo", "era", "solo".
SPANISH_STOPWORDS = frozenset(
    """
    de del la las el los lo le les un una unos unas al y o u e que qué se su sus en con
    para por como cómo cual cuál cuales cuáles cuando cuándo donde dónde quien quién
    cuanto cuánto cuanta cuánta cuantos cuántos este esta estos estas ese esa esos esas
    esto eso más mas pero porque ya muy también tambien entre sobre hasta desde hay
    está están estan ser son fue sea hace mi mis tu tus te nos os me ni
    """.split()
)
_QUERY_STOPWORDS = STOPWORDS | SPANISH_STOPWORDS


def split_identifier(token: str) -> list[str]:
    """``retryWithBackoff`` / ``retry_with_backoff`` -> ``[retry, with, backoff]``."""
    parts: list[str] = []
    for piece in token.split("_"):
        parts.extend(part.lower() for part in _BOUNDARY.split(piece) if part)
    return parts


def tokenize(text: str) -> list[str]:
    """Lowercased terms, with compound identifiers expanded into their parts.

    The whole identifier is kept as well, so an exact search for
    ``PaymentGatewayTimeout`` still outranks loose matches on ``timeout``.
    """
    tokens: list[str] = []
    for match in _IDENTIFIER.finditer(text):
        raw = match.group(0)
        parts = split_identifier(raw)
        if len(parts) > 1:
            tokens.append(raw.replace("_", "").lower())
        tokens.extend(parts)
    tokens.extend(match.group(0) for match in _NUMBER.finditer(text))
    return tokens


def content_terms(text: str) -> list[str]:
    """Tokens that carry meaning: no English or Spanish stopwords, no single characters."""
    return [t for t in tokenize(text) if t not in _QUERY_STOPWORDS and len(t) > 1]


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences.

    Hard-wrapped lines of one paragraph are joined first, so a sentence is never
    cut at a line break. List items, table rows and code lines stay separate, and
    headings are dropped.
    """
    paragraphs: list[str] = []
    current: list[str] = []
    in_fence = False

    def flush() -> None:
        if current:
            paragraphs.append(" ".join(current))
            current.clear()

    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith(("```", "~~~")):
            flush()
            in_fence = not in_fence
        elif not line or line.startswith("#"):
            flush()
        elif in_fence:
            flush()
            paragraphs.append(line)
        elif line.startswith("|"):
            flush()
            if not _TABLE_RULE.match(line):
                paragraphs.append(line)
        elif _LIST_ITEM.match(line):
            flush()
            current.append(_LIST_ITEM.sub("", line, count=1))
        else:
            current.append(line)
    flush()
    sentences: list[str] = []
    for paragraph in paragraphs:
        sentences.extend(s.strip() for s in _SENTENCE_END.split(paragraph) if s.strip())
    return sentences


def truncate(text: str, limit: int) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut.rstrip(",;:") + "..."
