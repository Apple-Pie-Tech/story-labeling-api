from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from app.config import Settings
from app.vector_store import StoryPoint

# Written into every point's and centroid's clustering payload and into centroid keys.
CLUSTERING_ALGORITHM = "agglomerative_cosine"


class ClusteringError(RuntimeError):
    pass


@dataclass(frozen=True)
class ClusterAssignments:
    labels: list[int]
    clusters_found: int
    noise_points: int


class AgglomerativeClusterer:
    """Average-linkage agglomerative clustering on cosine distance.

    Replaces HDBSCAN on the raw 1536-d vectors, which on the Feynman evaluation set
    (evals/kg_eval) found 2 clusters and left 92% of chunks as noise: density in that
    many dimensions is nearly uniform. Merging story chunks while their average cosine
    distance stays under ``cluster_distance_threshold`` scored 0.71 AMI against the
    book's chapters with 3% noise, needs no tuning by collection size, and is
    deterministic, so re-running on unchanged data gives the same map.

    Groups smaller than ``cluster_min_size`` are reported as noise (-1). Cluster ids are
    ordered by size, largest first.
    """

    def __init__(self, settings: Settings) -> None:
        self._distance_threshold = settings.cluster_distance_threshold
        self._min_size = settings.cluster_min_size

    def cluster(self, points: list[StoryPoint]) -> ClusterAssignments:
        if len(points) < max(self._min_size, 2):
            raise ClusteringError(
                "not enough points to cluster: "
                f"need at least {max(self._min_size, 2)}, got {len(points)} "
                "(tune this via the CLUSTER_MIN_SIZE setting)"
            )

        dimensions = {len(point.vector) for point in points}
        if len(dimensions) != 1:
            raise ClusteringError(f"mixed vector dimensions found: {sorted(dimensions)}")

        matrix = np.array([point.vector for point in points], dtype=np.float32)
        if not np.all(np.linalg.norm(matrix, axis=1) > 0):
            raise ClusteringError("zero-length vector found; cosine distance is undefined")

        from sklearn.cluster import AgglomerativeClustering

        raw = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=self._distance_threshold,
        ).fit_predict(matrix)

        sizes = Counter(int(label) for label in raw)
        kept = [label for label, size in sizes.most_common() if size >= self._min_size]
        renumber = {label: index for index, label in enumerate(kept)}
        labels = [renumber.get(int(label), -1) for label in raw]

        return ClusterAssignments(
            labels=labels,
            clusters_found=len(kept),
            noise_points=labels.count(-1),
        )
