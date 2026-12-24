"""Tests for the keyword fallback and the pre-ranking source mix."""

import ast
from dataclasses import dataclass
from pathlib import Path

from agents.curator.source_mix import round_robin_by_source
from agents.ranker.keyword_match import compile_keywords, matching_keywords

ROOT = Path(__file__).resolve().parents[1]


def _real_keywords():
    """Read _KEYWORD_SIGNALS from llm_scorer.py without importing its LLM dependencies."""
    tree = ast.parse((ROOT / "agents/ranker/llm_scorer.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "_KEYWORD_SIGNALS":
            return ast.literal_eval(node.value)
    raise AssertionError("_KEYWORD_SIGNALS not found")


PATTERNS = compile_keywords(_real_keywords())


def test_short_keywords_do_not_fire_inside_other_words():
    assert matching_keywords("film director wins national award", PATTERNS) == []
    assert matching_keywords("rain lashes chennai", PATTERNS) == []
    assert "ai" not in matching_keywords("minister said the software was delayed", PATTERNS)
    assert "war" not in matching_keywords("minister said the software was delayed", PATTERNS)
    assert matching_keywords("students warned ahead of exams", PATTERNS) == []


def test_whole_words_and_common_endings_still_match():
    assert matching_keywords("war in the region enters third week", PATTERNS) == ["war"]
    assert "election" in matching_keywords("state elections called for march", PATTERNS)
    assert "launch" in matching_keywords("isro launched a new satellite", PATTERNS)
    assert "ai" in matching_keywords("new ai-driven tutor for schools", PATTERNS)
    assert "gdp" in matching_keywords("india's gdp grew 7%", PATTERNS)


@dataclass
class Article:
    source_name: str
    n: int


def test_every_source_gets_a_share_before_the_cap():
    # The collector hands over 15 sources x 15 articles, grouped by source in config order.
    articles = [Article(f"source{s:02d}", n) for s in range(15) for n in range(15)]
    picked = round_robin_by_source(articles, 30)
    assert len(picked) == 30
    assert {a.source_name for a in picked} == {f"source{s:02d}" for s in range(15)}
    # Each source keeps its own order: its first two articles.
    assert [a.n for a in picked if a.source_name == "source07"] == [0, 1]


def test_old_behaviour_would_have_ranked_only_two_sources():
    articles = [Article(f"source{s:02d}", n) for s in range(15) for n in range(15)]
    assert {a.source_name for a in articles[:30]} == {"source00", "source01"}


def test_uneven_sources_and_small_inputs():
    articles = [Article("a", 0), Article("a", 1), Article("a", 2), Article("b", 0)]
    assert [(a.source_name, a.n) for a in round_robin_by_source(articles, 3)] == [("a", 0), ("b", 0), ("a", 1)]
    assert len(round_robin_by_source(articles, 30)) == 4
    assert round_robin_by_source([], 30) == []
    assert round_robin_by_source(articles, 0) == []
