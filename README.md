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
  queue `<stack>-topic-runs.fifo` (group `user_id`, deduplication id `sha256(user_id:input_id)`).
  The Lambda Web Adapter delivers each batch (one message, at most 3 invocations at once) to
  `POST /events` (`app/queue_handler.py`), which runs that user and reports a failed run's message
  in `batchItemFailures`. One message per invocation keeps each invocation to one run, so it fits
  the 900 s timeout; a larger batch could hold several users' runs in sequence and exceed it. A message whose `user_id` is not a UUID is moved to the dead-letter queue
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

## Topic names and links

- **Names are reused by overlap (ADR-0007).** A run reads the previous run's topics off the points
  (`clustering_cluster_id`, `clustering_theme`, `clustering_description`), clusters, then matches new
  topics to old ones one to one by the Jaccard overlap of their chunk keys (`app/naming.py`). At
  `TOPIC_NAME_REUSE_JACCARD` (0.8) or above the old name and description are kept with no model call;
  only unmatched topics are named. A placeholder `Cluster N` (naming failed) is never kept. Re-running
  an unchanged user makes no naming call. The result and the `topic_run_finished` log line report
  `named` (model calls) and `reused`. The threshold comes from an incremental replay of the Feynman
  set (`evals/kg_eval/README.md`, "Name reuse").
- **Write order.** Points, then centroids, then the delete of stale centroids, last.
- **Links (ADR-0008).** Each centroid carries `related_centroid_keys`: the S3 Vectors keys of its
  nearest other centroids by cosine in the same run (`app/links.py`, `RELATED_TOPIC_LIMIT` = 1), so
  a link never leaves the user's index. A lone topic has no key. data-provision-api draws the links.
  A test keeps a centroid's filterable metadata under the 2048-byte cap (424 bytes with the longest
  real label).

## Data flow: US cross-region naming

Topics are named with the Bedrock **US cross-region inference profile** `us.amazon.nova-pro-v1:0`
(`BEDROCK_LABELING_MODEL`), which has twice the in-region Nova Pro quota. Bedrock routes each call to
**us-east-1, us-east-2 or us-west-2**, so the chunk text sent for naming (up to 8 samples of 700
characters per topic) may be processed in any of those regions. Nothing is stored there. The labeling
role allows `bedrock:InvokeModel` on the profile and on the Nova Pro model in each of the three regions
(infrastructure `aws/iam.tf`, `aws_iam_role_policy.story_labeling`).
