"""The topic-run queue consumer, through the route Lambda delivers SQS batches to.

The Lambda Web Adapter posts each SQS batch to /events and returns the
response body to Lambda as the invocation result. Any HTTP status, even a 500,
counts as success there, so the response body is the only failure signal:
`batchItemFailures` names the messages SQS must keep (ADR-0006).
"""

from __future__ import annotations

import json
import logging

from fastapi.testclient import TestClient

from app.labeling import LabelingError
from app.main import app, get_events_dead_letter_factory, get_events_service_factory
from app.schemas import ClusterLabelResult

USER_A = "3f1c2a9e-6b7d-4e1a-9c2f-0d5e8b7a6c41"
USER_B = "9b2d7c41-0e5f-4a3b-8c6d-1f2e3a4b5c6d"


def result(status: str = "completed") -> ClusterLabelResult:
    return ClusterLabelResult(
        status=status,
        points_read=5,
        points_clustered=5,
        clusters_found=1,
        noise_points=0,
        points_updated=6,
    )


class RecordingService:
    def __init__(self, *, failing: set[str] = frozenset(), status: str = "completed") -> None:
        self.runs: list[str] = []
        self.failing = failing
        self.status = status

    async def run_for_user(self, user_id: str) -> ClusterLabelResult:
        self.runs.append(user_id)
        if user_id in self.failing:
            raise LabelingError("provider unavailable")
        return result(self.status)

    async def aclose(self) -> None:
        return None


class RecordingDeadLetterQueue:
    def __init__(self, *, failing: bool = False) -> None:
        self.sent: list[tuple[str, str]] = []
        self.failing = failing

    async def send(self, *, message_id: str, body: str) -> None:
        if self.failing:
            raise RuntimeError("sqs unavailable")
        self.sent.append((message_id, body))


def sqs_record(message_id: str, body: object) -> dict[str, object]:
    return {
        "messageId": message_id,
        "body": body if isinstance(body, str) else json.dumps(body),
        "eventSource": "aws:sqs",
        "attributes": {"MessageGroupId": "group"},
    }


def post_batch(service, dead_letters, records) -> dict[str, object]:
    return post_event(lambda: service, lambda: dead_letters, json.dumps({"Records": records}))


def post_event(build_service, build_dead_letters, content: str) -> dict[str, object]:
    app.dependency_overrides[get_events_service_factory] = lambda: build_service
    app.dependency_overrides[get_events_dead_letter_factory] = lambda: build_dead_letters
    try:
        response = TestClient(app).post(
            "/events", content=content, headers={"content-type": "application/json"}
        )
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 200
    return response.json()


def failed_ids(body: dict[str, object]) -> list[str]:
    return [item["itemIdentifier"] for item in body["batchItemFailures"]]


def test_a_batch_runs_each_user_once_however_many_recordings_they_made() -> None:
    service = RecordingService()
    dead_letters = RecordingDeadLetterQueue()

    body = post_batch(
        service,
        dead_letters,
        [
            sqs_record("m1", {"user_id": USER_A, "input_id": "a-1"}),
            sqs_record("m2", {"user_id": USER_B, "input_id": "b-1"}),
            sqs_record("m3", {"user_id": USER_A, "input_id": "a-2"}),
        ],
    )

    assert service.runs == [USER_A, USER_B]
    assert failed_ids(body) == []
    assert dead_letters.sent == []


def test_a_failed_run_keeps_only_that_users_messages_for_retry() -> None:
    service = RecordingService(failing={USER_A})

    body = post_batch(
        service,
        RecordingDeadLetterQueue(),
        [
            sqs_record("m1", {"user_id": USER_A, "input_id": "a-1"}),
            sqs_record("m2", {"user_id": USER_B, "input_id": "b-1"}),
            sqs_record("m3", {"user_id": USER_A, "input_id": "a-2"}),
        ],
    )

    assert service.runs == [USER_A, USER_B]
    assert failed_ids(body) == ["m1", "m3"]


def test_a_malformed_user_id_goes_straight_to_the_dead_letter_queue_without_a_run(
    caplog,
) -> None:
    service = RecordingService()
    dead_letters = RecordingDeadLetterQueue()
    bad = {"user_id": "not-a-uuid", "input_id": "x-1"}

    with caplog.at_level(logging.INFO):
        body = post_batch(
            service,
            dead_letters,
            [
                sqs_record("m1", bad),
                sqs_record("m2", "not json at all"),
                sqs_record("m3", {"user_id": USER_A.upper(), "input_id": "x-2"}),
                sqs_record("m4", {"user_id": USER_B, "input_id": "b-1"}),
            ],
        )

    assert service.runs == [USER_B]
    assert [message_id for message_id, _ in dead_letters.sent] == ["m1", "m2", "m3"]
    assert dead_letters.sent[0][1] == json.dumps(bad)
    # Acknowledged: SQS deletes it from the main queue, the copy is in the DLQ.
    assert failed_ids(body) == []
    assert "not-a-uuid" not in caplog.text


def test_a_malformed_message_that_cannot_be_dead_lettered_is_kept_for_redrive() -> None:
    service = RecordingService()

    body = post_batch(
        service,
        RecordingDeadLetterQueue(failing=True),
        [sqs_record("m1", {"user_id": "nope", "input_id": "x-1"})],
    )

    assert service.runs == []
    assert failed_ids(body) == ["m1"]


def test_empty_and_over_ceiling_runs_are_acknowledged() -> None:
    for status in ("empty", "ceiling_exceeded"):
        body = post_batch(
            RecordingService(status=status),
            RecordingDeadLetterQueue(),
            [sqs_record("m1", {"user_id": USER_A, "input_id": "a-1"})],
        )

        assert failed_ids(body) == []


def _raise(message: str):
    raise RuntimeError(message)


def test_a_service_that_cannot_be_built_keeps_every_message_for_retry(caplog) -> None:
    records = [
        sqs_record("m1", {"user_id": USER_A, "input_id": "secret-input"}),
        sqs_record("m2", {"user_id": USER_B, "input_id": "i2"}),
    ]

    with caplog.at_level(logging.ERROR):
        body = post_event(
            lambda: _raise("settings unavailable"),
            lambda: RecordingDeadLetterQueue(),
            json.dumps({"Records": records}),
        )

    assert failed_ids(body) == ["m1", "m2"]
    assert "secret-input" not in caplog.text


def test_a_dead_letter_queue_that_cannot_be_built_keeps_every_message_for_retry() -> None:
    service = RecordingService()
    records = [sqs_record("m1", {"user_id": USER_A, "input_id": "i1"})]

    body = post_event(
        lambda: service, lambda: _raise("sqs client failed"), json.dumps({"Records": records})
    )

    assert failed_ids(body) == ["m1"]
    assert service.runs == []


def test_a_body_that_is_not_an_sqs_event_fails_the_whole_batch() -> None:
    # Lambda counts an empty itemIdentifier as a complete batch failure, so
    # SQS keeps every message rather than deleting a batch nobody could read.
    body = post_event(lambda: RecordingService(), lambda: None, "not json")

    assert body == {"batchItemFailures": [{"itemIdentifier": ""}]}
