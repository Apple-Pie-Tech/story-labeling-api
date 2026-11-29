from app.naming import Topic, existing_topics, match_topics
from app.vector_store import StoryPoint


def point(key: str, cluster_id: int, theme: str, description: str | None = None) -> StoryPoint:
    payload: dict[str, object] = {
        "clustering_cluster_id": cluster_id,
        "clustering_theme": theme,
        "clustering_is_noise": cluster_id == -1,
    }
    if description is not None:
        payload["clustering_description"] = description
    return StoryPoint(point_id=key, vector=[1.0], text=key, payload=payload)


def keys(*names: str) -> frozenset[str]:
    return frozenset(names)


def test_existing_topics_are_read_from_the_points_current_topic_fields() -> None:
    points = [
        point("a", 0, "Safecracking", "Opening safes."),
        point("b", 0, "Safecracking", "Opening safes."),
        point("c", 1, "Brazil Samba"),
        point("n", -1, "Noise / Outliers"),
        StoryPoint(point_id="new", vector=[1.0], text="new", payload={}),
    ]

    topics = existing_topics(points)

    assert sorted(topics, key=lambda t: t.theme) == [
        Topic(theme="Brazil Samba", description=None, member_keys=keys("c")),
        Topic(theme="Safecracking", description="Opening safes.", member_keys=keys("a", "b")),
    ]


def test_a_topic_that_failed_to_get_a_name_is_not_kept() -> None:
    # "Cluster N" is the fallback when naming failed; reusing it would make the
    # placeholder permanent.
    points = [point("a", 3, "Cluster 3"), point("b", 3, "Cluster 3")]

    assert existing_topics(points) == []


def test_an_unchanged_topic_keeps_its_name() -> None:
    old = [Topic("Safecracking", None, keys("a", "b", "c"))]

    assert match_topics(old, {0: keys("a", "b", "c")}, threshold=0.8) == {0: old[0]}


def test_a_large_topic_gaining_one_chunk_keeps_its_name() -> None:
    members = [f"k{i}" for i in range(9)]
    old = [Topic("Safecracking", None, frozenset(members))]

    # 9 of 10 members shared: Jaccard 0.9.
    matches = match_topics(old, {0: frozenset([*members, "new"])}, threshold=0.8)

    assert matches == {0: old[0]}


def test_a_small_topic_gaining_one_chunk_is_renamed_below_the_threshold() -> None:
    old = [Topic("Safecracking", None, keys("a", "b", "c"))]

    # 3 of 4 shared: Jaccard 0.75.
    assert match_topics(old, {0: keys("a", "b", "c", "d")}, threshold=0.8) == {}


def test_matching_is_one_to_one_and_the_closest_pair_wins() -> None:
    old = [Topic("Safecracking", None, keys("a", "b", "c", "d"))]

    # Both halves overlap the old topic by 0.5; at a low threshold only one may
    # take its name, and the larger overlap wins.
    matches = match_topics(
        old, {0: keys("a", "b", "c"), 1: keys("d", "e")}, threshold=0.2
    )

    assert matches == {0: old[0]}


def test_new_topics_never_share_a_reused_name() -> None:
    old = [
        Topic("Safecracking", None, keys("a", "b", "c")),
        Topic("Brazil Samba", None, keys("x", "y", "z")),
    ]

    matches = match_topics(
        old, {0: keys("x", "y", "z"), 1: keys("a", "b", "c"), 2: keys("q", "r", "s")},
        threshold=0.8,
    )

    assert matches == {0: old[1], 1: old[0]}
