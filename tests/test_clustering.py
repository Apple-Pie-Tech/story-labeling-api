import pytest

from app.clustering import CLUSTERING_ALGORITHM, AgglomerativeClusterer, ClusteringError
from app.config import Settings
from app.vector_store import StoryPoint


def point(point_id: str, vector: list[float]) -> StoryPoint:
    return StoryPoint(point_id=point_id, vector=vector, text=point_id, payload={})


def two_topics_and_an_outlier() -> list[StoryPoint]:
    # Five points near the x axis, three near the y axis, one off on the z axis.
    return [
        point("a1", [1.0, 0.05, 0.0]),
        point("a2", [1.0, 0.0, 0.05]),
        point("a3", [0.95, 0.1, 0.0]),
        point("a4", [1.0, 0.08, 0.02]),
        point("a5", [0.98, 0.02, 0.06]),
        point("b1", [0.05, 1.0, 0.0]),
        point("b2", [0.1, 0.95, 0.02]),
        point("b3", [0.0, 1.0, 0.07]),
        point("z1", [0.0, 0.0, 1.0]),
    ]


def test_groups_points_by_cosine_and_marks_the_outlier_as_noise() -> None:
    clusterer = AgglomerativeClusterer(Settings(_env_file=None))

    labels = clusterer.cluster(two_topics_and_an_outlier()).labels

    assert len(set(labels[:5])) == 1
    assert len(set(labels[5:8])) == 1
    assert labels[0] != labels[5]
    assert labels[8] == -1


def test_cluster_ids_are_ordered_largest_first() -> None:
    clusterer = AgglomerativeClusterer(Settings(_env_file=None))

    assignments = clusterer.cluster(two_topics_and_an_outlier())

    assert assignments.labels[:5] == [0] * 5
    assert assignments.labels[5:8] == [1] * 3
    assert assignments.clusters_found == 2
    assert assignments.noise_points == 1


def test_groups_smaller_than_cluster_min_size_become_noise() -> None:
    clusterer = AgglomerativeClusterer(Settings(_env_file=None, cluster_min_size=4))

    labels = clusterer.cluster(two_topics_and_an_outlier()).labels

    assert labels[:5] == [0] * 5
    assert labels[5:] == [-1] * 4


def test_distance_threshold_comes_from_settings() -> None:
    clusterer = AgglomerativeClusterer(Settings(_env_file=None, cluster_distance_threshold=0.0001))

    assignments = clusterer.cluster(two_topics_and_an_outlier())

    assert assignments.clusters_found == 0
    assert assignments.noise_points == 9


def test_defaults_match_the_evaluated_configuration() -> None:
    settings = Settings(_env_file=None)

    assert settings.cluster_distance_threshold == 0.66
    assert settings.cluster_min_size == 3
    assert CLUSTERING_ALGORITHM == "agglomerative_cosine"


def test_cluster_error_names_counts_and_setting() -> None:
    clusterer = AgglomerativeClusterer(Settings(_env_file=None, cluster_min_size=3))

    with pytest.raises(ClusteringError, match="not enough points") as exc_info:
        clusterer.cluster([point("1", [0.1, 0.2]), point("2", [0.2, 0.3])])

    message = str(exc_info.value)
    assert "got 2" in message
    assert "need at least 3" in message
    assert "CLUSTER_MIN_SIZE" in message


def test_cluster_raises_on_mixed_dimensions() -> None:
    clusterer = AgglomerativeClusterer(Settings(_env_file=None, cluster_min_size=2))

    with pytest.raises(ClusteringError, match="mixed vector dimensions"):
        clusterer.cluster([point("1", [0.1, 0.2]), point("2", [0.2, 0.3, 0.4])])


def test_cluster_raises_on_zero_vector() -> None:
    clusterer = AgglomerativeClusterer(Settings(_env_file=None, cluster_min_size=2))

    with pytest.raises(ClusteringError, match="zero-length vector"):
        clusterer.cluster([point("1", [0.0, 0.0]), point("2", [0.2, 0.3]), point("3", [0.3, 0.2])])
