import json
import logging
import uuid
from dataclasses import dataclass

import pytest

from app.clustering import CLUSTERING_ALGORITHM, ClusterAssignments
from app.config import Settings
from app.labeling import ClusterTheme
from app.service import ClusterLabelingService
from app.vector_store import (
    CentroidPoint,
    LoadedPoints,
    PointClusteringUpdate,
    StoryPoint,
    VectorIndexNotFoundError,
)


class FakeStore:
    def __init__(
        self,
        points: list[StoryPoint],
        *,
        centroid_keys: tuple[str, ...] = (),
    ) -> None:
        self.points = points
        self.centroid_keys = centroid_keys
        self.updates: list[PointClusteringUpdate] | None = None
        self.centroids: list[CentroidPoint] | None = None
        self.existing_centroid_keys: tuple[str, ...] | None = None
        self.indexes: list[str] = []
        self.loaded = False

    async def count_keys(self, index: str) -> int:
        self.indexes.append(index)
        return len(self.points) + len(self.centroid_keys)

    async def load_points(self, index: str) -> LoadedPoints:
        self.indexes.append(index)
        self.loaded = True
        return LoadedPoints(
            points_read=len(self.points),
            valid_points=self.points,
            centroid_keys=self.centroid_keys,
        )

    async def save_clustering_payloads(
        self,
        index: str,
        updates: list[PointClusteringUpdate],
    ) -> int:
        self.indexes.append(index)
        self.updates = list(updates)
        return len(updates)

    async def replace_centroid_points(
        self,
        index: str,
        centroids: list[CentroidPoint],
        *,
        existing_centroid_keys: tuple[str, ...] = (),
        owner_user_id: str,
    ) -> int:
        self.indexes.append(index)
        self.owner_user_id = owner_user_id
        self.centroids = centroids
        self.existing_centroid_keys = tuple(existing_centroid_keys)
        return len(centroids)

    async def aclose(self) -> None:
        return None


def clustering_by_point(store: FakeStore) -> dict[str, dict[str, object]]:
    assert store.updates is not None
    return {update.point.point_id: update.clustering for update in store.updates}


@dataclass
class FakeClusterer:
    labels: list[int]

    def cluster(self, points: list[StoryPoint]) -> ClusterAssignments:
        return ClusterAssignments(
            labels=self.labels,
            clusters_found=len({label for label in self.labels if label != -1}),
            noise_points=sum(1 for label in self.labels if label == -1),
        )


class FakeLabeler:
    async def label_cluster(self, cluster_id: int, points: list[StoryPoint]) -> ClusterTheme:
        if cluster_id == 1:
            raise RuntimeError("provider unavailable")
        return ClusterTheme(theme="Kitchen Stories", description="Memories around food.")


def make_points() -> list[StoryPoint]:
    return [
        StoryPoint(point_id="a", vector=[0.1, 0.2], text="apple", payload={}),
        StoryPoint(point_id="b", vector=[0.2, 0.3], text="pie", payload={}),
        StoryPoint(point_id="c", vector=[9.0, 9.1], text="science", payload={}),
        StoryPoint(point_id="d", vector=[7.0, 7.1], text="outlier", payload={}),
    ]


USER_ID = "3f1c2a9e-6b7d-4e1a-9c2f-0d5e8b7a6c41"
USER_INDEX = "user-d14581b9f6c0f42d3050e80d04d7cdc7"


@pytest.mark.asyncio
async def test_service_writes_cluster_theme_and_noise_payloads() -> None:
    store = FakeStore(make_points())
    service = ClusterLabelingService(
        Settings(),
        store=store,
        clusterer=FakeClusterer(labels=[0, 0, 1, -1]),
        labeler=FakeLabeler(),
    )

    result = await service.run_for_user(USER_ID)

    assert result.status == "completed"
    assert result.points_read == 4
    assert result.points_clustered == 4
    assert result.clusters_found == 2
    assert result.noise_points == 1
    assert result.points_updated == 6

    clustering = clustering_by_point(store)
    assert clustering["a"] == {
        "algorithm": CLUSTERING_ALGORITHM,
        "scope": "user_index_original_embedding_space",
        "cluster_id": 0,
        "theme": "Kitchen Stories",
        "description": "Memories around food.",
        "is_noise": False,
    }
    assert clustering["c"] == {
        "algorithm": CLUSTERING_ALGORITHM,
        "scope": "user_index_original_embedding_space",
        "cluster_id": 1,
        "theme": "Cluster 1",
        "description": None,
        "is_noise": False,
    }
    assert clustering["d"] == {
        "algorithm": CLUSTERING_ALGORITHM,
        "scope": "user_index_original_embedding_space",
        "cluster_id": -1,
        "theme": "Noise / Outliers",
        "description": None,
        "is_noise": True,
    }

    # The clustering result is written as flat `clustering_*` keys, because S3
    # Vectors rejects a nested metadata object outright. `is_centroid` stays
    # unprefixed: data-provision-api's `_extract_label` reads it there to set
    # `is_central`, and this service's read pass uses it both to keep centroids
    # out of the next clustering run and to find stale ones to delete.
    # A null description is dropped rather than stored -- an absent key and a
    # null mean the same thing to every reader.
    assert store.centroids == [
        CentroidPoint(
            point_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"centroid:{CLUSTERING_ALGORITHM}:0")),
            vector=[0.15000000596046448, 0.25],
            payload={
                "related_centroid_keys": [centroid_key(1)],
                "is_centroid": True,
                "clustering_algorithm": CLUSTERING_ALGORITHM,
                "clustering_scope": "user_index_original_embedding_space",
                "clustering_centroid_key": f"centroid:{CLUSTERING_ALGORITHM}:0",
                "clustering_cluster_id": 0,
                "clustering_theme": "Kitchen Stories",
                "clustering_description": "Memories around food.",
                "clustering_is_noise": False,
            },
        ),
        CentroidPoint(
            point_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"centroid:{CLUSTERING_ALGORITHM}:1")),
            vector=[9.0, 9.100000381469727],
            payload={
                "related_centroid_keys": [centroid_key(0)],
                "is_centroid": True,
                "clustering_algorithm": CLUSTERING_ALGORITHM,
                "clustering_scope": "user_index_original_embedding_space",
                "clustering_centroid_key": f"centroid:{CLUSTERING_ALGORITHM}:1",
                "clustering_cluster_id": 1,
                "clustering_theme": "Cluster 1",
                "clustering_is_noise": False,
            },
        ),
    ]


@pytest.mark.asyncio
async def test_a_failed_naming_call_is_logged_with_the_cluster_id_only(caplog) -> None:
    service = ClusterLabelingService(
        Settings(),
        store=FakeStore(make_points()),
        clusterer=FakeClusterer(labels=[0, 0, 1, -1]),
        labeler=FakeLabeler(),
    )

    with caplog.at_level(logging.ERROR):
        await service.run_for_user(USER_ID)

    [record] = [r for r in caplog.records if "topic_naming_failed" in r.getMessage()]
    assert record.getMessage() == "topic_naming_failed cluster_id=1"
    assert record.exc_info is not None
    assert not any(p.text in caplog.text for p in make_points())


@pytest.mark.asyncio
async def test_the_centroid_keys_from_the_read_pass_reach_the_write() -> None:
    """DeleteVectors has no filter, so the store needs the keys the read saw.

    Without this hand-off a shrinking corpus keeps centroids for clusters that
    no longer exist, and /universe shows phantom central points.
    """
    store = FakeStore(make_points(), centroid_keys=("centroid-key-0", "centroid-key-9"))
    service = ClusterLabelingService(
        Settings(),
        store=store,
        clusterer=FakeClusterer(labels=[0, 0, 1, -1]),
        labeler=FakeLabeler(),
    )

    await service.run_for_user(USER_ID)

    assert store.existing_centroid_keys == ("centroid-key-0", "centroid-key-9")


def test_centroid_point_id_is_stable_and_unique_per_cluster() -> None:
    """The centroid key is the identity contract across runs.

    S3 Vectors accepts any string as a key, so the UUID5 is no longer forced by
    the backend as it was by Qdrant (E49). It is kept because the same cluster
    must land on the same key every run: otherwise each run adds a new centroid
    instead of replacing the previous one.
    """
    import uuid as _uuid

    from app.service import _centroid_point

    point = _centroid_point(
        cluster_id=0,
        vector=[0.0, 1.0],
        theme=ClusterTheme(theme="Morning Rides", description=None),
    )

    # Raises ValueError if not a well-formed UUID.
    _uuid.UUID(point.point_id)

    # Stable across calls, and distinct per cluster.
    again = _centroid_point(0, [0.0, 1.0], ClusterTheme(theme="Other", description=None))
    other = _centroid_point(1, [0.0, 1.0], ClusterTheme(theme="Morning Rides", description=None))
    assert point.point_id == again.point_id
    assert point.point_id != other.point_id

    # The human-readable key stays available for tracing.
    assert point.payload["clustering_centroid_key"] == f"centroid:{CLUSTERING_ALGORITHM}:0"


@pytest.mark.asyncio
async def test_a_run_reads_and_writes_only_the_users_own_index() -> None:
    """Points, centroids and the stale delete all target one user's index."""
    store = FakeStore(make_points(), centroid_keys=("stale",))
    service = ClusterLabelingService(
        Settings(),
        store=store,
        clusterer=FakeClusterer(labels=[0, 0, 1, -1]),
        labeler=FakeLabeler(),
    )

    await service.run_for_user(USER_ID)

    assert set(store.indexes) == {USER_INDEX}
    assert store.existing_centroid_keys == ("stale",)


class MissingIndexStore(FakeStore):
    async def load_points(self, index: str) -> LoadedPoints:
        raise VectorIndexNotFoundError(index)


@pytest.mark.asyncio
async def test_a_user_with_no_index_is_an_empty_no_op_run() -> None:
    store = MissingIndexStore([])
    service = ClusterLabelingService(
        Settings(),
        store=store,
        clusterer=FakeClusterer(labels=[]),
        labeler=FakeLabeler(),
    )

    result = await service.run_for_user(USER_ID)

    assert result.status == "empty"
    assert result.points_read == 0
    assert store.updates is None
    assert store.centroids is None


@pytest.mark.asyncio
async def test_a_non_uuid_user_id_is_refused_before_any_read() -> None:
    store = FakeStore(make_points())
    service = ClusterLabelingService(
        Settings(),
        store=store,
        clusterer=FakeClusterer(labels=[0, 0, 1, -1]),
        labeler=FakeLabeler(),
    )

    with pytest.raises(ValueError):
        await service.run_for_user("user-123")
    assert store.indexes == []


@pytest.mark.asyncio
async def test_centroids_are_written_as_owned_by_the_runs_user() -> None:
    """data-provision-api drops any point not owned by the caller, centroids too."""
    store = FakeStore(make_points())
    service = ClusterLabelingService(
        Settings(),
        store=store,
        clusterer=FakeClusterer(labels=[0, 0, 1, -1]),
        labeler=FakeLabeler(),
    )

    await service.run_for_user(USER_ID)

    assert store.owner_user_id == USER_ID


@pytest.mark.asyncio
async def test_a_user_with_fewer_chunks_than_one_topic_needs_gets_an_empty_run() -> None:
    # On the queue path an error here would be retried three times and then
    # dead-lettered, for a user who simply has not recorded enough yet.
    store = FakeStore(make_points()[:2])
    labeler = FakeLabeler()
    service = ClusterLabelingService(Settings(cluster_min_size=3), store=store, labeler=labeler)

    result = await service.run_for_user(USER_ID)

    assert result.status == "empty"
    assert result.points_read == 2
    assert result.clusters_found == 0
    assert store.updates is None
    assert store.centroids is None


@pytest.mark.asyncio
async def test_a_run_over_the_chunk_ceiling_stops_before_reading_any_vector(caplog) -> None:
    store = FakeStore(make_points())
    labeler = FakeLabeler()
    service = ClusterLabelingService(
        Settings(clustering_chunk_ceiling=3), store=store, labeler=labeler
    )

    with caplog.at_level(logging.INFO):
        result = await service.run_for_user(USER_ID)

    assert result.status == "ceiling_exceeded"
    assert store.loaded is False
    assert store.updates is None
    events = [json.loads(r.getMessage()) for r in caplog.records if "ceiling" in r.getMessage()]
    assert events == [
        {
            "event": "clustering_ceiling_exceeded",
            "user_id_hash": USER_INDEX.removeprefix("user-"),
            "chunks": 4,
            "ceiling": 3,
        }
    ]
    assert not any(p.text in caplog.text for p in make_points())


@pytest.mark.asyncio
async def test_a_run_at_the_chunk_ceiling_still_clusters() -> None:
    store = FakeStore(make_points())
    service = ClusterLabelingService(
        Settings(clustering_chunk_ceiling=4),
        store=store,
        clusterer=FakeClusterer(labels=[0, 0, 0, -1]),
        labeler=FakeLabeler(),
    )

    result = await service.run_for_user(USER_ID)

    assert result.status == "completed"


class CountingLabeler:
    def __init__(self) -> None:
        self.calls: list[int] = []

    async def label_cluster(self, cluster_id: int, points: list[StoryPoint]) -> ClusterTheme:
        self.calls.append(cluster_id)
        return ClusterTheme(theme=f"Fresh {cluster_id}", description="New name.")


def labelled_points() -> list[StoryPoint]:
    """Points as the previous run left them: two named topics and one noise point."""

    def labelled(key: str, cluster_id: int, theme: str) -> StoryPoint:
        return StoryPoint(
            point_id=key,
            vector=[float(ord(key)), 1.0],
            text=key,
            payload={
                "user_id": USER_ID,
                "clustering_cluster_id": cluster_id,
                "clustering_theme": theme,
                "clustering_description": f"About {theme}.",
                "clustering_is_noise": cluster_id == -1,
            },
        )

    return [
        labelled("a", 0, "Safecracking"),
        labelled("b", 0, "Safecracking"),
        labelled("c", 0, "Safecracking"),
        labelled("x", 1, "Brazil Samba"),
        labelled("y", 1, "Brazil Samba"),
        labelled("z", 1, "Brazil Samba"),
        labelled("n", -1, "Noise / Outliers"),
    ]


@pytest.mark.asyncio
async def test_rerunning_an_unchanged_user_makes_no_naming_call_and_keeps_every_name() -> None:
    store = FakeStore(labelled_points())
    labeler = CountingLabeler()
    # The clusterer may renumber topics between runs; names follow members, not ids.
    service = ClusterLabelingService(
        Settings(),
        store=store,
        clusterer=FakeClusterer(labels=[1, 1, 1, 0, 0, 0, -1]),
        labeler=labeler,
    )

    result = await service.run_for_user(USER_ID)

    assert labeler.calls == []
    assert (result.named, result.reused) == (0, 2)
    clustering = clustering_by_point(store)
    assert clustering["a"]["theme"] == "Safecracking"
    assert clustering["a"]["description"] == "About Safecracking."
    assert clustering["x"]["theme"] == "Brazil Samba"
    assert {c.payload["clustering_theme"] for c in store.centroids or []} == {
        "Safecracking",
        "Brazil Samba",
    }


@pytest.mark.asyncio
async def test_only_a_topic_that_changed_past_the_threshold_is_named() -> None:
    store = FakeStore(labelled_points())
    labeler = CountingLabeler()
    # "c" and the noise point move to the samba topic: safecracking keeps 2 of
    # 3 members (0.67), samba keeps 3 of 5 (0.6). At a 0.65 threshold only
    # safecracking keeps its name.
    service = ClusterLabelingService(
        Settings(topic_name_reuse_jaccard=0.65),
        store=store,
        clusterer=FakeClusterer(labels=[0, 0, 1, 1, 1, 1, 1]),
        labeler=labeler,
    )

    result = await service.run_for_user(USER_ID)

    assert labeler.calls == [1]
    assert (result.named, result.reused) == (1, 1)
    clustering = clustering_by_point(store)
    assert clustering["a"]["theme"] == "Safecracking"
    assert clustering["x"]["theme"] == "Fresh 1"


@pytest.mark.asyncio
async def test_a_run_names_at_most_the_cap_and_the_next_run_names_the_rest(caplog) -> None:
    labels = [0, 0, 1, 1, 2, 2]
    points = [
        StoryPoint(point_id=key, vector=[float(ord(key)), 1.0], text=key, payload={})
        for key in "abcdef"
    ]
    settings = Settings(max_new_topic_names_per_run=2, cluster_min_size=2)

    async def run(points: list[StoryPoint]) -> tuple[list[int], FakeStore]:
        store, labeler = FakeStore(points), CountingLabeler()
        service = ClusterLabelingService(
            settings, store=store, clusterer=FakeClusterer(labels=labels), labeler=labeler
        )
        result = await service.run_for_user(USER_ID)
        assert result.named == len(labeler.calls)
        return labeler.calls, store

    calls, store = await run(points)
    assert calls == [0, 1]
    written = clustering_by_point(store)
    assert written["e"]["theme"] == "Cluster 2"
    assert "topic_naming_capped new_topics=3 named=2" in caplog.text

    relabelled = [
        StoryPoint(
            point_id=point.point_id,
            vector=point.vector,
            text=point.text,
            payload={f"clustering_{k}": v for k, v in written[point.point_id].items()},
        )
        for point in points
    ]
    calls, store = await run(relabelled)
    assert calls == [2]
    assert clustering_by_point(store)["a"]["theme"] == "Fresh 0"


def centroid_key(cluster_id: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"centroid:{CLUSTERING_ALGORITHM}:{cluster_id}"))


@pytest.mark.asyncio
async def test_each_centroid_links_to_its_nearest_topic_by_cosine() -> None:
    points = [
        StoryPoint(point_id=f"p{i}", vector=vector, text="t", payload={})
        for i, vector in enumerate([[1.0, 0.0], [1.0, 0.0], [0.9, 0.1], [0.9, 0.1], [0.0, 1.0]])
    ]
    store = FakeStore(points)
    service = ClusterLabelingService(
        Settings(),
        store=store,
        clusterer=FakeClusterer(labels=[0, 0, 1, 1, 2]),
        labeler=CountingLabeler(),
    )

    await service.run_for_user(USER_ID)

    links = {c.point_id: c.payload["related_centroid_keys"] for c in store.centroids or []}
    assert links == {
        centroid_key(0): [centroid_key(1)],
        centroid_key(1): [centroid_key(0)],
        centroid_key(2): [centroid_key(1)],
    }


@pytest.mark.asyncio
async def test_a_single_topic_has_no_link() -> None:
    store = FakeStore(make_points()[:3])
    service = ClusterLabelingService(
        Settings(),
        store=store,
        clusterer=FakeClusterer(labels=[0, 0, 0]),
        labeler=CountingLabeler(),
    )

    await service.run_for_user(USER_ID)

    assert "related_centroid_keys" not in (store.centroids or [])[0].payload


# The longest name Nova Pro gave any Feynman topic across the eval label runs
# (evals/kg_eval/runs/*/labels-*.json), 45 bytes.
LONGEST_REAL_LABEL = "Psychiatric evaluations during military draft"


@pytest.mark.asyncio
async def test_a_centroid_with_the_longest_real_label_fits_the_filterable_metadata_cap() -> None:
    """S3 Vectors caps filterable metadata at 2048 bytes per vector (ADR-0008)."""
    from app.links import RELATED_TOPIC_LIMIT
    from app.service import _centroid_point
    from app.vector_store import (
        MAX_FILTERABLE_METADATA_BYTES,
        NON_FILTERABLE_METADATA_KEYS,
        S3VectorsStoryStore,
    )

    class Client:
        def put_vectors(self, **kwargs: object) -> dict[str, object]:
            self.vectors = kwargs["vectors"]
            return {}

        def delete_vectors(self, **kwargs: object) -> dict[str, object]:
            return {}

    centroid = _centroid_point(
        9999,
        [0.1, 0.2],
        ClusterTheme(theme=LONGEST_REAL_LABEL, description="x" * 2000),
        related_keys=[centroid_key(n) for n in range(RELATED_TOPIC_LIMIT)],
    )
    client = Client()
    store = S3VectorsStoryStore(Settings(s3_vector_bucket="bucket"), client=client)

    # Raises VectorStoreError when the filterable part breaches the cap.
    await store.replace_centroid_points(USER_INDEX, [centroid], owner_user_id=USER_ID)

    metadata = client.vectors[0]["metadata"]
    filterable = {k: v for k, v in metadata.items() if k not in NON_FILTERABLE_METADATA_KEYS}
    size = len(json.dumps(filterable, separators=(",", ":")).encode())
    assert size < MAX_FILTERABLE_METADATA_BYTES // 2
    assert metadata["related_centroid_keys"] == [centroid_key(0)]
