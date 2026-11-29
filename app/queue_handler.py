"""Consume the topic-run queue: one run per user per batch (ADR-0006).

data-ingestion sends `{user_id, input_id}` to an SQS FIFO queue grouped by
user id, so SQS never hands out two batches holding the same user at once and
a user's runs never overlap. The event-source mapping's batch size is 1, so a
batch is one message and one run: several users' runs in one invocation could
add up past the 900 s timeout. The coalescing below (one run per user, however
many of their recordings a batch holds) still holds for any batch size.

The Lambda Web Adapter posts each batch to /events and returns the response
body as the invocation result, and Lambda treats any HTTP status as success.
So nothing here may raise: every failure is reported per message in
`batchItemFailures` (ReportBatchItemFailures), and everything else is deleted.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Protocol

from app.schemas import ClusterLabelResult
from app.user_index import INDEX_NAME_PREFIX, index_name, require_uuid

logger = logging.getLogger(__name__)

# The group malformed messages share in the FIFO dead-letter queue. There is no
# valid user to group them by, and their order does not matter.
MALFORMED_MESSAGE_GROUP = "malformed"

RunForUser = Callable[[str], Awaitable[ClusterLabelResult]]


class DeadLetterQueue(Protocol):
    async def send(self, *, message_id: str, body: str) -> None: ...


class SqsDeadLetterQueue:
    """Moves a malformed message to the dead-letter queue on its first receive.

    A user id that is not a UUID can never succeed, so waiting for three
    receives (the redrive policy) would only delay it by hours.
    """

    def __init__(self, queue_url: str, *, region: str, client: Any | None = None) -> None:
        self._queue_url = queue_url
        self._client = client or import_module("boto3").client("sqs", region_name=region)

    async def send(self, *, message_id: str, body: str) -> None:
        await asyncio.to_thread(
            self._client.send_message,
            QueueUrl=self._queue_url,
            MessageBody=body,
            MessageGroupId=MALFORMED_MESSAGE_GROUP,
            MessageDeduplicationId=message_id,
        )


@dataclass(frozen=True)
class _Message:
    message_id: str
    body: str


async def handle_topic_run_batch(
    event: Mapping[str, Any],
    *,
    run_for_user: RunForUser,
    dead_letter_queue: DeadLetterQueue | None,
) -> dict[str, list[dict[str, str]]]:
    failed: list[str] = []
    messages_by_user: dict[str, list[str]] = {}

    for message in _messages(event):
        user_id = _user_id(message.body)
        if user_id is None:
            if not await _dead_letter(message, dead_letter_queue):
                failed.append(message.message_id)
            continue
        messages_by_user.setdefault(user_id, []).append(message.message_id)

    # One user at a time inside an invocation; the event-source mapping's
    # maximum concurrency (3) is what runs users in parallel.
    for user_id, message_ids in messages_by_user.items():
        if not await _run(user_id, len(message_ids), run_for_user):
            failed.extend(message_ids)

    return {"batchItemFailures": [{"itemIdentifier": message_id} for message_id in failed]}


def batch_failure(event: Mapping[str, Any]) -> dict[str, list[dict[str, str]]]:
    """Report every message in the batch as failed, so SQS keeps them all."""
    return {
        "batchItemFailures": [
            {"itemIdentifier": message.message_id} for message in _messages(event)
        ]
    }


# Lambda treats an empty itemIdentifier as a complete batch failure. Returned
# when the body cannot be read, so no message id is known.
WHOLE_BATCH_FAILURE: dict[str, list[dict[str, str]]] = {
    "batchItemFailures": [{"itemIdentifier": ""}]
}


def _messages(event: Mapping[str, Any]) -> list[_Message]:
    records = event.get("Records") if isinstance(event, Mapping) else None
    if not isinstance(records, list):
        return []
    messages: list[_Message] = []
    for record in records:
        if not isinstance(record, Mapping):
            continue
        message_id = record.get("messageId")
        if not isinstance(message_id, str) or not message_id:
            continue
        body = record.get("body")
        messages.append(_Message(message_id=message_id, body=body if isinstance(body, str) else ""))
    return messages


def _user_id(body: str) -> str | None:
    try:
        payload = json.loads(body)
        return require_uuid(payload["user_id"])
    except (ValueError, TypeError, KeyError):
        return None


async def _dead_letter(message: _Message, dead_letter_queue: DeadLetterQueue | None) -> bool:
    # The body is not logged: whatever it holds was not written by ingest.
    if dead_letter_queue is None:
        logger.error(
            "topic_run_malformed message_id=%s: no dead-letter queue configured", message.message_id
        )
        return False
    try:
        await dead_letter_queue.send(message_id=message.message_id, body=message.body)
    except Exception:
        logger.exception(
            "topic_run_malformed message_id=%s: dead-lettering failed", message.message_id
        )
        return False
    logger.warning(
        "topic_run_malformed message_id=%s: moved to the dead-letter queue", message.message_id
    )
    return True


async def _run(user_id: str, message_count: int, run_for_user: RunForUser) -> bool:
    user_id_hash = index_name(user_id).removeprefix(INDEX_NAME_PREFIX)
    started = time.monotonic()
    try:
        result = await run_for_user(user_id)
    except Exception:
        logger.exception(
            "topic_run_failed user_id_hash=%s messages=%d seconds=%.1f",
            user_id_hash,
            message_count,
            time.monotonic() - started,
        )
        return False
    logger.info(
        "topic_run_finished user_id_hash=%s messages=%d status=%s chunks=%d topics=%d"
        " named=%d reused=%d seconds=%.1f",
        user_id_hash,
        message_count,
        result.status,
        result.points_clustered,
        result.clusters_found,
        result.named,
        result.reused,
        time.monotonic() - started,
    )
    return True
