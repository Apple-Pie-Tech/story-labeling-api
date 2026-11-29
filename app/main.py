import json
import logging
from collections.abc import AsyncIterator, Callable
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request

from app.clustering import ClusteringError
from app.config import Settings, get_settings
from app.labeling import LabelingError
from app.queue_handler import (
    WHOLE_BATCH_FAILURE,
    DeadLetterQueue,
    SqsDeadLetterQueue,
    batch_failure,
    handle_topic_run_batch,
)
from app.schemas import ClusterLabelResult
from app.service import ClusterLabelingService
from app.user_index import require_uuid
from app.vector_store import VectorStoreError

logger = logging.getLogger(__name__)

# The service's own INFO lines (one per topic run) reach CloudWatch only with a
# handler: uvicorn configures its own loggers, not this one, and Python's
# fallback handler prints WARNING and above only.
_app_logger = logging.getLogger("app")
if not _app_logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    _app_logger.addHandler(_handler)
    _app_logger.setLevel(logging.INFO)

app = FastAPI(title="Apple Pie Story Labeling API", version="0.1.0")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


async def get_cluster_labeling_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> AsyncIterator[ClusterLabelingService]:
    service = ClusterLabelingService(settings)
    try:
        yield service
    finally:
        await service.aclose()


def get_dead_letter_queue(
    settings: Annotated[Settings, Depends(get_settings)],
) -> DeadLetterQueue | None:
    if not settings.topic_run_dead_letter_queue_url:
        return None
    return SqsDeadLetterQueue(
        settings.topic_run_dead_letter_queue_url, region=settings.aws_region
    )


ServiceFactory = Callable[[], ClusterLabelingService]
DeadLetterFactory = Callable[[], DeadLetterQueue | None]


def get_events_service_factory() -> ServiceFactory:
    # A factory rather than the service itself: /events must build it inside
    # its own try, because a dependency that raises turns into an HTTP error
    # Lambda would count as success, deleting the whole batch.
    return lambda: ClusterLabelingService(get_settings())


def get_events_dead_letter_factory() -> DeadLetterFactory:
    return lambda: get_dead_letter_queue(get_settings())


@app.post("/events")
async def topic_run_events(
    request: Request,
    build_service: Annotated[ServiceFactory, Depends(get_events_service_factory)],
    build_dead_letter_queue: Annotated[
        DeadLetterFactory, Depends(get_events_dead_letter_factory)
    ],
) -> dict[str, list[dict[str, str]]]:
    # Where the Lambda Web Adapter posts each SQS batch from the topic-run
    # queue (AWS_LWA_PASS_THROUGH_PATH defaults to /events). Reachable through
    # the IAM-authorized function URL too, so a caller needs the same rights as
    # for /cluster-labels. See app/queue_handler.py.
    #
    # Lambda treats any HTTP status as success, so nothing here may raise or
    # let FastAPI answer 422/500: the body is parsed and the dependencies are
    # built by hand, and a failure reports the batch back. Logged without
    # message bodies.
    try:
        event = json.loads(await request.body())
    except (ValueError, UnicodeDecodeError):
        logger.error("topic_run_events_unreadable: the body is not JSON")
        return WHOLE_BATCH_FAILURE
    if not isinstance(event, dict):
        logger.error("topic_run_events_unreadable: the body is not an SQS event")
        return WHOLE_BATCH_FAILURE

    try:
        service = build_service()
    except Exception:
        logger.exception("topic_run_events_setup_failed: could not build the service")
        return batch_failure(event)
    try:
        try:
            dead_letter_queue = build_dead_letter_queue()
        except Exception:
            logger.exception(
                "topic_run_events_setup_failed: could not build the dead-letter queue"
            )
            return batch_failure(event)
        return await handle_topic_run_batch(
            event, run_for_user=service.run_for_user, dead_letter_queue=dead_letter_queue
        )
    finally:
        await service.aclose()


@app.post("/cluster-labels", response_model=ClusterLabelResult)
async def cluster_labels(
    service: Annotated[ClusterLabelingService, Depends(get_cluster_labeling_service)],
    x_ingest_user_id: Annotated[str | None, Header()] = None,
    x_ingest_input_id: Annotated[str | None, Header()] = None,
    x_ingest_source: Annotated[str | None, Header()] = None,
) -> ClusterLabelResult:
    # Rebuilds the topics of one user, named by data-ingestion from the verified
    # token's `sub`. The function URL is IAM-authorized, so only ingest's role
    # (and an operator) can call this; the id is still validated, because it
    # names the index the run reads, writes and deletes in.
    try:
        user_id = require_uuid(x_ingest_user_id or "")
    except ValueError as exc:
        raise HTTPException(
            status_code=400, detail="x-ingest-user-id must be a user UUID"
        ) from exc

    # The other two headers only trace which ingest triggered the run.
    if x_ingest_input_id or x_ingest_source:
        logger.info(
            "cluster-labels triggered by ingest input_id=%s source=%s",
            x_ingest_input_id,
            x_ingest_source,
        )

    try:
        return await service.run_for_user(user_id)
    except ClusteringError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LabelingError as exc:
        raise HTTPException(status_code=502, detail="labeling_unavailable") from exc
    except VectorStoreError as exc:
        raise HTTPException(status_code=503, detail="vector_store_unavailable") from exc
    except Exception as exc:
        # Log the traceback before collapsing to an opaque 500. Without this an
        # unexpected failure is invisible: the client sees "internal_server_error"
        # and the service log shows nothing but the access line.
        logger.exception("cluster-labels failed with an unhandled error")
        raise HTTPException(status_code=500, detail="internal_server_error") from exc
