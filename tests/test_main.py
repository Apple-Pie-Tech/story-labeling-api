import logging

import pytest
from fastapi.testclient import TestClient

from app.clustering import ClusteringError
from app.labeling import LabelingError
from app.main import app, get_cluster_labeling_service
from app.schemas import ClusterLabelResult
from app.vector_store import VectorStoreError

USER_ID = "3f1c2a9e-6b7d-4e1a-9c2f-0d5e8b7a6c41"
USER_HEADERS = {"x-ingest-user-id": USER_ID}


class FakeClusterLabelingService:
    def __init__(self) -> None:
        self.user_ids: list[str] = []

    async def run_for_user(self, user_id: str) -> ClusterLabelResult:
        self.user_ids.append(user_id)
        return ClusterLabelResult(
            status="completed",
            points_read=5,
            points_clustered=4,
            clusters_found=2,
            noise_points=1,
            points_updated=6,
        )


class FailingClusteringService:
    async def run_for_user(self, user_id: str) -> ClusterLabelResult:
        raise ClusteringError("not enough points")


class FailingLabelingService:
    async def run_for_user(self, user_id: str) -> ClusterLabelResult:
        raise LabelingError("provider unavailable")


class FailingVectorStoreService:
    async def run_for_user(self, user_id: str) -> ClusterLabelResult:
        raise VectorStoreError("S3 Vectors list_vectors failed")


class FailingUnexpectedService:
    async def run_for_user(self, user_id: str) -> ClusterLabelResult:
        raise RuntimeError("boom")


def test_health() -> None:
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_cluster_labels_returns_expected_contract() -> None:
    app.dependency_overrides[get_cluster_labeling_service] = lambda: FakeClusterLabelingService()
    client = TestClient(app)

    try:
        response = client.post("/cluster-labels", headers=USER_HEADERS)
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {
        "status": "completed",
        "points_read": 5,
        "points_clustered": 4,
        "clusters_found": 2,
        "noise_points": 1,
        "points_updated": 6,
        "named": 0,
        "reused": 0,
    }


def test_cluster_labels_logs_ingest_trigger_headers(caplog) -> None:
    app.dependency_overrides[get_cluster_labeling_service] = lambda: FakeClusterLabelingService()
    client = TestClient(app)

    try:
        with caplog.at_level(logging.INFO):
            response = client.post(
                "/cluster-labels",
                headers={
                    **USER_HEADERS,
                    "x-ingest-input-id": "input-123",
                    "x-ingest-source": "pdf-parser",
                },
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert "input-123" in caplog.text
    assert "pdf-parser" in caplog.text


def test_cluster_labels_maps_clustering_errors_to_400() -> None:
    app.dependency_overrides[get_cluster_labeling_service] = lambda: FailingClusteringService()
    client = TestClient(app)

    try:
        response = client.post("/cluster-labels", headers=USER_HEADERS)
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 400
    assert response.json() == {"detail": "not enough points"}


def test_cluster_labels_maps_labeling_errors_to_502() -> None:
    app.dependency_overrides[get_cluster_labeling_service] = lambda: FailingLabelingService()
    client = TestClient(app)

    try:
        response = client.post("/cluster-labels", headers=USER_HEADERS)
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 502
    assert response.json() == {"detail": "labeling_unavailable"}


def test_cluster_labels_maps_vector_store_errors_to_503() -> None:
    app.dependency_overrides[get_cluster_labeling_service] = lambda: FailingVectorStoreService()
    client = TestClient(app)

    try:
        response = client.post("/cluster-labels", headers=USER_HEADERS)
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 503
    assert response.json() == {"detail": "vector_store_unavailable"}


def test_cluster_labels_maps_unexpected_errors_to_500() -> None:
    app.dependency_overrides[get_cluster_labeling_service] = lambda: FailingUnexpectedService()
    client = TestClient(app)

    try:
        response = client.post("/cluster-labels", headers=USER_HEADERS)
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 500
    assert response.json() == {"detail": "internal_server_error"}


def test_cluster_labels_runs_for_the_user_in_the_header() -> None:
    service = FakeClusterLabelingService()
    app.dependency_overrides[get_cluster_labeling_service] = lambda: service
    client = TestClient(app)

    try:
        response = client.post("/cluster-labels", headers=USER_HEADERS)
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert service.user_ids == [USER_ID]


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"x-ingest-user-id": ""},
        {"x-ingest-user-id": "user-123"},
        {"x-ingest-user-id": USER_ID.upper()},
    ],
)
def test_cluster_labels_refuses_a_missing_or_malformed_user_id(headers: dict[str, str]) -> None:
    """There is no whole-collection run any more: no valid user, no run."""
    service = FakeClusterLabelingService()
    app.dependency_overrides[get_cluster_labeling_service] = lambda: service
    client = TestClient(app)

    try:
        response = client.post("/cluster-labels", headers=headers)
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 400
    assert response.json() == {"detail": "x-ingest-user-id must be a user UUID"}
    assert service.user_ids == []
