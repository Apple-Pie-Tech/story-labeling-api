"""Keep a topic's name when the topic barely changed (ADR-0007).

A run reads the topics the previous run left on the points, clusters afresh,
then matches each new topic to at most one old topic by the Jaccard overlap of
their member keys. A match at or above the threshold keeps the old name and
description with no model call; only unmatched topics are named. Overlap uses
chunk keys only, never text.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from app.vector_store import StoryPoint

# What a topic is called when naming it failed. Never reused: a placeholder
# kept by overlap would never get a real name.
_FALLBACK_THEME = re.compile(r"Cluster -?\d+")


def fallback_theme(cluster_id: int) -> str:
    return f"Cluster {cluster_id}"


@dataclass(frozen=True)
class Topic:
    theme: str
    description: str | None
    member_keys: frozenset[str]


def existing_topics(points: Iterable[StoryPoint]) -> list[Topic]:
    """The topics the previous run wrote, from each point's current topic fields."""
    members: dict[int, list[StoryPoint]] = defaultdict(list)
    for point in points:
        cluster_id = point.payload.get("clustering_cluster_id")
        theme = point.payload.get("clustering_theme")
        if not isinstance(cluster_id, int) or cluster_id < 0 or not isinstance(theme, str):
            continue
        members[cluster_id].append(point)

    topics: list[Topic] = []
    for cluster_points in members.values():
        theme = Counter(p.payload["clustering_theme"] for p in cluster_points).most_common(1)[0][0]
        if _FALLBACK_THEME.fullmatch(theme):
            continue
        description = next(
            (
                p.payload["clustering_description"]
                for p in cluster_points
                if p.payload.get("clustering_theme") == theme
                and isinstance(p.payload.get("clustering_description"), str)
            ),
            None,
        )
        topics.append(
            Topic(
                theme=theme,
                description=description,
                member_keys=frozenset(p.point_id for p in cluster_points),
            )
        )
    return topics


def match_topics(
    old: Sequence[Topic],
    new: Mapping[int, frozenset[str]],
    *,
    threshold: float,
) -> dict[int, Topic]:
    """Map new cluster ids to the old topic whose name they keep, one to one.

    Pairs are taken greedily by descending overlap, so when two new topics
    could claim one old name, the closer one gets it.
    """
    owner = {key: index for index, topic in enumerate(old) for key in topic.member_keys}
    pairs: list[tuple[float, int, int]] = []
    for cluster_id, members in new.items():
        for old_index in {owner[key] for key in members if key in owner}:
            old_members = old[old_index].member_keys
            score = len(members & old_members) / len(members | old_members)
            if score >= threshold:
                pairs.append((score, cluster_id, old_index))

    matches: dict[int, Topic] = {}
    taken: set[int] = set()
    for _, cluster_id, old_index in sorted(pairs, key=lambda p: (-p[0], p[1], p[2])):
        if cluster_id in matches or old_index in taken:
            continue
        matches[cluster_id] = old[old_index]
        taken.add(old_index)
    return matches
