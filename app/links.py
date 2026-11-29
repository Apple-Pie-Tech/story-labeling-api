"""Link each topic to its nearest topic (ADR-0008).

Centroids come from one run over one user's index, so every link stays inside
that user's map by construction. data-provision-api draws these links.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

# How many related topics each centroid lists. 1 gives about one link per
# topic on the Feynman set (40 links for 44 topics, 30% same theme, against
# 946 and 6% for all-to-all). Raising it is top-k linking.
RELATED_TOPIC_LIMIT = 1


def nearest_centroid_keys(
    centroids: Mapping[str, Sequence[float]],
    k: int = RELATED_TOPIC_LIMIT,
) -> dict[str, list[str]]:
    """For each centroid key, the keys of its k nearest other centroids by cosine.

    Ties go to the smaller key, so equal inputs give equal links.
    """
    keys = sorted(centroids)
    if len(keys) < 2 or k < 1:
        return {key: [] for key in keys}

    matrix = np.array([centroids[key] for key in keys], dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    unit = matrix / np.where(norms == 0, 1.0, norms)
    similarity = unit @ unit.T
    np.fill_diagonal(similarity, -np.inf)

    links: dict[str, list[str]] = {}
    for row, key in enumerate(keys):
        # A stable sort on negated similarity keeps the smaller key on ties.
        order = np.argsort(-similarity[row], kind="stable")[:k]
        links[key] = [keys[column] for column in order]
    return links
