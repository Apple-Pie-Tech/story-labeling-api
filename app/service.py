from __future__ import annotations

import json
import logging
import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from app.clustering import CLUSTERING_ALGORITHM, AgglomerativeClusterer, ClusterAssignments
from app.config import Settings
from app.labeling import BedrockClusterLabeler, ClusterTheme
from app.links import nearest_centroid_keys
from app.naming import existing_topics, fallback_theme, match_topics
from app.schemas import ClusterLabelResult
from app.user_index import INDEX_NAME_PREFIX, index_name
from app.vector_store import (
    CentroidPoint,
    LoadedPoints,
    PointClusteringUpdate,
    S3VectorsStoryStore,
    StoryPoint,
    VectorIndexNotFoundError,
    clustering_metadata,
)

# What one run clusters: every chunk in a single user's index, on the original
# embedding vectors (no dimensionality reduction). Written to each payload so a
# reader can tell how a topic was formed.
CLUSTERING_SCOPE = "user_index_original_embedding_space"

logger = logging.getLogger(__name__)


class Clusterer(Protocol):
    def cluster(self, points: list[StoryPoint]) -> ClusterAssignments: ...


class Labeler(Protocol):
    async def label_cluster(self, cluster_id: int, points: list[StoryPoint]) -> ClusterTheme: ...


class StoryStore(Protocol):
    async def count_keys(self, index: str) -> int: ...

    async def load_points(self, index: str) -> LoadedPoints: ...

    async def save_clustering_payloads(
        self,
        index: str,
        updates: Sequence[PointClusteringUpdate],
    ) -> int: ...

    async def replace_centroid_points(
        self,
        index: str,
        centroids: Sequence[CentroidPoint],
        *,
        existing_centroid_keys: Sequence[str] = (),
        owner_user_id: str,
    ) -> int: ...

    async def aclose(self) -> None: ...


@dataclass(frozen=True)
class ClusterWriteSet:
    point_updates: list[PointClusteringUpdate]
    centroid_points: list[CentroidPoint]
    named: int
    reused: int


class ClusterLabelingService:
    def __init__(
        self,
        settings: Settings,
        *,
        store: StoryStore | None = None,
        clusterer: Clusterer | None = None,
        labeler: Labeler | None = None,
    ) -> None:
        self._min_topic_size = max(settings.cluster_min_size, 2)
        self._chunk_ceiling = settings.clustering_chunk_ceiling
        self._reuse_threshold = settings.topic_name_reuse_jaccard
        self._max_new_names = settings.max_new_topic_names_per_run
        self._store = store or S3VectorsStoryStore(settings)
        self._clusterer = clusterer or AgglomerativeClusterer(settings)
        self._labeler = labeler or BedrockClusterLabeler(settings)

    async def aclose(self) -> None:
        close_store = getattr(self._store, "aclose", None)
        if close_store is not None:
            await close_store()

        close_labeler = getattr(self._labeler, "aclose", None)
        if close_labeler is not None:
            await close_labeler()

    async def run_for_user(self, user_id: str) -> ClusterLabelResult:
        """Rebuild one user's topics from their own index, and nothing else.

        The single entry point for a topic run, behind both the queue consumer
        (app/queue_handler.py, ADR-0006) and the HTTP route. Every read, write
        and the stale centroid delete go to `index_name(user_id)`, so other
        users' points, topics and centroids are unreachable from here. A user
        with no index yet, or too few chunks for one topic, has nothing to
        label, and the run is an "empty" no-op. A user over the chunk ceiling
        gets "ceiling_exceeded" before any vector is read.

        Raises ValueError when `user_id` is not a canonical UUID.
        """
        index = index_name(user_id)
        try:
            # Keys only, no vectors: what decides whether this run fits in memory
            # must not itself need that memory.
            key_count = await self._store.count_keys(index)
            if key_count > self._chunk_ceiling:
                return self._ceiling_exceeded(index, key_count)
            loaded = await self._store.load_points(index)
        except VectorIndexNotFoundError:
            return _empty_result(points_read=0)

        # Too few chunks for even one topic is "nothing to do yet", not an
        # error: on the queue path an error is retried and then dead-lettered.
        if len(loaded.valid_points) < self._min_topic_size:
            return _empty_result(points_read=loaded.points_read)

        assignments = self._clusterer.cluster(loaded.valid_points)
        write_set = await self._build_write_set(loaded.valid_points, assignments.labels)
        points_updated = await self._store.save_clustering_payloads(
            index, write_set.point_updates
        )
        centroids_updated = await self._store.replace_centroid_points(
            index,
            write_set.centroid_points,
            existing_centroid_keys=loaded.centroid_keys,
            owner_user_id=user_id,
        )

        return ClusterLabelResult(
            status="completed",
            points_read=loaded.points_read,
            points_clustered=len(loaded.valid_points),
            clusters_found=assignments.clusters_found,
            noise_points=assignments.noise_points,
            points_updated=points_updated + centroids_updated,
            named=write_set.named,
            reused=write_set.reused,
        )

    def _ceiling_exceeded(self, index: str, key_count: int) -> ClusterLabelResult:
        # One structured, searchable event. The user is named by their index
        # hash, never by id, and nothing from a chunk is logged.
        logger.warning(
            json.dumps(
                {
                    "event": "clustering_ceiling_exceeded",
                    "user_id_hash": index.removeprefix(INDEX_NAME_PREFIX),
                    "chunks": key_count,
                    "ceiling": self._chunk_ceiling,
                }
            )
        )
        return ClusterLabelResult(
            status="ceiling_exceeded",
            points_read=0,
            points_clustered=0,
            clusters_found=0,
            noise_points=0,
            points_updated=0,
        )

    async def _build_write_set(
        self,
        points: list[StoryPoint],
        labels: list[int],
    ) -> ClusterWriteSet:
        if len(points) != len(labels):
            raise RuntimeError("point and cluster label count mismatch")

        points_by_cluster: dict[int, list[StoryPoint]] = defaultdict(list)
        for point, label in zip(points, labels, strict=True):
            if label != -1:
                points_by_cluster[label].append(point)

        # Names follow members, not cluster ids: the previous run's topics are
        # read off the points before this run's result replaces them.
        matches = match_topics(
            existing_topics(points),
            {
                cluster_id: frozenset(point.point_id for point in cluster_points)
                for cluster_id, cluster_points in points_by_cluster.items()
            },
            threshold=self._reuse_threshold,
        )

        unnamed = sorted(points_by_cluster.keys() - matches.keys())
        to_name = frozenset(unnamed[: self._max_new_names])
        if len(unnamed) > len(to_name):
            logger.warning(
                "topic_naming_capped new_topics=%d named=%d", len(unnamed), len(to_name)
            )

        themes: dict[int, ClusterTheme] = {}
        for cluster_id, cluster_points in sorted(points_by_cluster.items()):
            if cluster_id in matches:
                kept = matches[cluster_id]
                themes[cluster_id] = ClusterTheme(theme=kept.theme, description=kept.description)
                continue
            if cluster_id not in to_name:
                themes[cluster_id] = ClusterTheme(
                    theme=fallback_theme(cluster_id), description=None
                )
                continue
            try:
                themes[cluster_id] = await self._labeler.label_cluster(cluster_id, cluster_points)
            except Exception:
                # The cluster id only: the prompt and the chunks hold the
                # user's words, and none of that belongs in a log line.
                logger.exception("topic_naming_failed cluster_id=%d", cluster_id)
                themes[cluster_id] = ClusterTheme(
                    theme=fallback_theme(cluster_id),
                    description=None,
                )

        centroids = {
            cluster_id: _median_centroid(cluster_points)
            for cluster_id, cluster_points in points_by_cluster.items()
        }

        updates: list[PointClusteringUpdate] = []
        for point, label in zip(points, labels, strict=True):
            if label == -1:
                updates.append(
                    PointClusteringUpdate(point=point, clustering=_noise_payload())
                )
                continue

            theme = themes[label]
            updates.append(
                PointClusteringUpdate(
                    point=point,
                    clustering={
                        "algorithm": CLUSTERING_ALGORITHM,
                        "scope": CLUSTERING_SCOPE,
                        "cluster_id": label,
                        "theme": theme.theme,
                        "description": theme.description,
                        "is_noise": False,
                    },
                )
            )

        links = nearest_centroid_keys(
            {_centroid_point_id(cluster_id): vector for cluster_id, vector in centroids.items()}
        )
        centroid_points = [
            _centroid_point(
                cluster_id,
                centroids[cluster_id],
                themes[cluster_id],
                related_keys=links[_centroid_point_id(cluster_id)],
            )
            for cluster_id in sorted(points_by_cluster)
        ]

        return ClusterWriteSet(
            point_updates=updates,
            centroid_points=centroid_points,
            named=len(to_name),
            reused=len(matches),
        )


def _empty_result(*, points_read: int) -> ClusterLabelResult:
    return ClusterLabelResult(
        status="empty",
        points_read=points_read,
        points_clustered=0,
        clusters_found=0,
        noise_points=0,
        points_updated=0,
    )


def _noise_payload() -> dict[str, object]:
    return {
        "algorithm": CLUSTERING_ALGORITHM,
        "scope": CLUSTERING_SCOPE,
        "cluster_id": -1,
        "theme": "Noise / Outliers",
        "description": None,
        "is_noise": True,
    }


def _median_centroid(points: list[StoryPoint]) -> list[float]:
    matrix = np.array([point.vector for point in points], dtype=np.float32)
    return [float(value) for value in np.median(matrix, axis=0)]


def _centroid_point_id(cluster_id: int) -> str:
    # S3 Vectors keys are plain strings, so the UUID5 is no longer forced by the
    # backend as it was by Qdrant (E49). It is kept because it is the identity
    # contract: the same cluster must land on the same key across runs so a
    # centroid is replaced rather than duplicated. The readable key stays in the
    # payload.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"centroid:{CLUSTERING_ALGORITHM}:{cluster_id}"))


def _centroid_point(
    cluster_id: int,
    vector: list[float],
    theme: ClusterTheme,
    *,
    related_keys: list[str] | tuple[str, ...] = (),
) -> CentroidPoint:
    centroid_key = f"centroid:{CLUSTERING_ALGORITHM}:{cluster_id}"
    # Unprefixed, like `is_centroid`: a cross-service contract that
    # data-provision-api reads to draw topic links (ADR-0008). The keys are
    # this run's centroid keys in the same index. Omitted when there is no
    # other topic to link to.
    related = {"related_centroid_keys": list(related_keys)} if related_keys else {}
    return CentroidPoint(
        point_id=_centroid_point_id(cluster_id),
        vector=vector,
        payload={
            **related,
            # Unprefixed, unlike every other clustering key: this is what
            # data-provision-api's reader checks to mark a point as central, and
            # what the next run's read pass uses to keep centroids out of
            # clustering and to find stale ones to delete.
            "is_centroid": True,
            **clustering_metadata(
                {
                    "algorithm": CLUSTERING_ALGORITHM,
                    "scope": CLUSTERING_SCOPE,
                    "centroid_key": centroid_key,
                    "cluster_id": cluster_id,
                    "theme": theme.theme,
                    "description": theme.description,
                    "is_noise": False,
                }
            ),
        },
    )
