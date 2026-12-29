"""Tokenisation that keeps the signals a spam filter needs.

Numbers and URLs carry as much information as words in spam ("claim your prize",
"call 0800..."), so they are replaced with typed placeholders rather than
dropped, and the surrounding words stay untouched.
"""

from __future__ import annotations

import re
from typing import Iterable

URL = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL = re.compile(r"\S+@\S+\.\S+")
MONEY = re.compile(r"(?:[$£€]\s?\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)?\s?(?:usd|gbp|egp|eur))", re.IGNORECASE)
NUMBER = re.compile(r"\d+")
WORD = re.compile(r"[a-z][a-z'’-]+")

# Words that only add noise in short messages.
STOPWORDS = frozenset(
    "a an the and or but if of to in on at for with is are was were be been it its this that "
    "i you he she we they me him her us them my your our their as by from so not no do does did".split()
)


def tokenize(text: str) -> list[str]:
    text = text.lower()
    tokens: list[str] = []

    text = URL.sub(" __url__ ", text)
    text = EMAIL.sub(" __email__ ", text)
    text = MONEY.sub(" __money__ ", text)

    for match in re.finditer(r"__[a-z]+__|[a-z][a-z'’-]+|\d+", text):
        token = match.group(0)
        if token.startswith("__"):
            tokens.append(token)
        elif token.isdigit():
            tokens.append("__number__" if len(token) < 7 else "__longnumber__")
        elif token not in STOPWORDS and len(token) > 1:
            tokens.append(token)
    return tokens


def ngrams(tokens: Iterable[str], n: int = 2) -> list[str]:
    """Word n-grams, joined with an underscore so they never collide with words."""
    items = list(tokens)
    if n <= 1:
        return items
    return [f"{items[i]}_{items[i + 1]}" for i in range(len(items) - n + 1)]
