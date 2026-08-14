"""Shared, scorer-compatible evidence matching for student layers."""

from __future__ import annotations

import re
import unicodedata


_WS_RE = re.compile(r"\s+")


def normalise(text) -> str:
    """Match the scorer: NFC, case-folded, with whitespace collapsed."""
    if not isinstance(text, str):
        return ""
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def line_supports(body, text) -> bool:
    """Whether ``text`` is contained in one document line after normalisation."""
    claim = normalise(text)
    if not claim:
        return False
    return any(claim in normalise(line) for line in str(body).splitlines())


def document_was_observed(doc, observed_text: str) -> bool:
    """Accept a full fetch or a search result that named the document."""
    if doc is None:
        return False
    body = normalise(getattr(doc, "body", ""))
    observed = normalise(observed_text)
    if body and body in observed:
        return True
    doc_id = getattr(doc, "doc_id", "")
    return isinstance(doc_id, str) and bool(doc_id) and doc_id in observed_text


def observed_sources(ctx, text) -> list:
    """Observed documents whose one line supports ``text``."""
    corpus = getattr(ctx, "corpus", None)
    if corpus is None:
        return []
    observed = getattr(ctx, "observed_text", "")
    return [
        doc
        for doc in corpus.docs
        if document_was_observed(doc, observed) and line_supports(doc.body, text)
    ]
