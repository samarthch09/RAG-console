"""Shared text utilities: tokenisation and a small English stopword list."""
from __future__ import annotations

import re

TOKEN_RE = re.compile(r"[a-z0-9]+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
STOPWORDS = frozenset(
    "a an and are as at be been but by can do does for from has have how i if in is it its "
    "of on or should so than that the their them then there these they this to was we were "
    "what when where which who why will with within you your our must may any all not no".split()
)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS]
