"""Pick which articles go to the LLM ranker when there are too many.

The collector returns articles grouped by source, in the order of
config/sources.yaml, with up to `max_articles_per_source` from each. Taking
the first N of that list sends only the first two or three sources to the
ranker. Taking articles round-robin across sources, each source's own order
kept, gives every source a share before any source gets a second turn.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Callable, Sequence, TypeVar

T = TypeVar("T")


def round_robin_by_source(
    articles: Sequence[T],
    limit: int,
    source_of: Callable[[T], str] = lambda a: getattr(a, "source_name", ""),
) -> list[T]:
    """Return at most `limit` articles, one per source per round."""
    if limit <= 0:
        return []
    groups: "OrderedDict[str, list[T]]" = OrderedDict()
    for article in articles:
        groups.setdefault(source_of(article), []).append(article)

    picked: list[T] = []
    depth = 0
    while len(picked) < limit:
        added = False
        for items in groups.values():
            if depth < len(items):
                picked.append(items[depth])
                added = True
                if len(picked) == limit:
                    break
        if not added:
            break
        depth += 1
    return picked
