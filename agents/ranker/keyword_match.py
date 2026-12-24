"""Whole-word keyword matching for the ranker's keyword fallback.

A plain substring test lets short keywords fire inside unrelated words:
"war" in "award" or "software", "ai" in "said" or "rain". Matching on word
boundaries, with a few common endings allowed ("wars", "elections",
"launched", "updating"), keeps the fallback scores tied to the story.
"""

from __future__ import annotations

import re
from typing import Iterable

_ENDINGS = r"(?:s|es|ed|ing)?"


def compile_keywords(keywords: Iterable[str]) -> dict[str, re.Pattern[str]]:
    """Build one case-insensitive whole-word pattern per keyword."""
    return {kw: re.compile(rf"\b{re.escape(kw)}{_ENDINGS}\b", re.IGNORECASE) for kw in keywords}


def matching_keywords(text: str, patterns: dict[str, re.Pattern[str]]) -> list[str]:
    """Return the keywords that appear in `text` as whole words, in pattern order."""
    return [kw for kw, pattern in patterns.items() if pattern.search(text)]
