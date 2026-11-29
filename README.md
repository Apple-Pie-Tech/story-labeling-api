# Apple Pie Story Labeling API

Minimal API that clusters Qdrant story chunk embeddings with average-linkage agglomerative clustering on cosine distance, labels each cluster with Azure OpenAI, computes each non-noise cluster centroid as the per-dimension median vector, and writes the metadata back to Qdrant.

## Endpoints

- `GET /health`
- `POST /cluster-labels`

## Configuration

```text
QDRANT_URL=http://qdrant:6333
QDRANT_API_KEY=
QDRANT_COLLECTION=apple_pie_story_chunks
QDRANT_SCROLL_BATCH_SIZE=256
QDRANT_UPDATE_BATCH_SIZE=64
CLUSTER_DISTANCE_THRESHOLD=0.66
CLUSTER_MIN_SIZE=3
AZURE_OPENAI_ENDPOINT=
AZURE_OPENAI_API_KEY=
AZURE_OPENAI_API_VERSION=2024-10-21
AZURE_OPENAI_LABELING_DEPLOYMENT=gpt-4o-mini
LLM_CLUSTER_SAMPLE_SIZE=8
LLM_SAMPLE_MAX_CHARS=700
```

## Local Development

```bash
uv run pytest
uv run uvicorn app.main:app --reload --port 8001
```

For the stable local route-contract check used by CI parity, run:

```bash
uv run pytest tests/test_main.py -q
```

Run a labeling job:

```bash
curl -X POST http://localhost:8001/cluster-labels
```

## Per-user topic runs

A run rebuilds **one user's** topics from that user's own S3 Vectors index (ADR-0002, ADR-0003):

- **Queue (normal trigger, ADR-0006).** data-ingestion sends `{user_id, input_id}` to the SQS FIFO
  queue `<stack>-topic-runs.fifo` (group `user_id`, deduplication `input_id`). The Lambda Web
  Adapter delivers each batch (up to 10 messages, at most 3 invocations at once) to `POST /events`
  (`app/queue_handler.py`), which runs each user once per batch and reports failed users' messages
  in `batchItemFailures`. A message whose `user_id` is not a UUID is moved to the dead-letter queue
  on first receive; a run that fails three receives lands there too. The function timeout is 900 s.
- **HTTP (admin and local runs).** `POST /cluster-labels` requires `X-Ingest-User-Id: <canonical
  UUID>` (400 otherwise) and calls the same `run_for_user`. There is no whole-collection run. The
  function URL is IAM-authorized.
- **Chunk ceiling.** A run first counts the index's keys. Over `CLUSTERING_CHUNK_CEILING` it logs one
  `clustering_ceiling_exceeded` event (index hash, count, ceiling, no text), returns
  `status: "ceiling_exceeded"` and is not retried. The value is measured in
  `evals/kg_eval/README.md` ("Chunk ceiling"). Fewer chunks than one topic needs is `"empty"`.
- `ClusterLabelingService.run_for_user(user_id)` (`app/service.py`) is the single entry point. It
  reads, writes and deletes stale centroids only in `index_name(user_id)` (`app/user_index.py`,
  `user-` + `sha256(user_id)[:32]`, the same rule as the other services). A user with no index yet
  gets `status: "empty"` and nothing is written.
- The IAM role can list, get, put and delete vectors on `index/user-*`, and cannot create or list
  indexes.

Run one user's topics by hand (signed, against the dev function URL):

```bash
eval "$(aws configure export-credentials --format env)"
uvx awscurl --service lambda --region us-east-1 -X POST \
  -H "x-ingest-user-id: <user uuid>" "<story-labeling function URL>cluster-labels"
```
