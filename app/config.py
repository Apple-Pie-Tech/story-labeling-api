from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # S3 Vectors bucket, created by Terraform. Each run reads and writes one
    # user's index in it, named by app/user_index.py (ADR-0003).
    s3_vector_bucket: str | None = None
    # Capped by the service at its own limits: ListVectors returns at most 1000
    # per page, PutVectors accepts at most 500 per call.
    vector_list_batch_size: int = 500
    vector_put_batch_size: int = 500

    # Agglomerative clustering (app/clustering.py). Chunks join a topic while their
    # average cosine distance stays below the threshold; topics with fewer chunks than
    # the minimum are noise. Both values were chosen on the Feynman evaluation set
    # (evals/kg_eval), where 0.66 matched the book's chapter structure best.
    cluster_distance_threshold: float = 0.66
    cluster_min_size: int = 3
    # The most keys (chunks plus centroids) one run will cluster. Clustering
    # memory grows with the square of the chunk count, so past this the run
    # stops before reading any vector, logs `clustering_ceiling_exceeded` and
    # is not retried (ADR-0006). Measured on the dev Lambda at 2048 MB: 525 MB
    # at 2.5k chunks, 893 MB at 5k, 1789 MB at 10k, out of memory at 12k
    # (fitted limit about 11.3k). 7,500 is about 70% of that, rounded down.
    # Changing the function's memory changes this. evals/kg_eval/README.md,
    # "Chunk ceiling".
    clustering_chunk_ceiling: int = 7500
    # A new topic keeps an old topic's name, with no model call, when the
    # Jaccard overlap of their chunk keys is at least this (ADR-0007). 0.8 was
    # confirmed by the incremental replay of the Feynman set
    # (evals/kg_eval/README.md, "Name reuse").
    topic_name_reuse_jaccard: float = 0.8
    # The most topics one run asks the model to name, which bounds what a single
    # run can cost (ADR-0014). Topics past it get the "Cluster N" placeholder,
    # which is never reused, so the next run names them. A whole book makes 44.
    max_new_topic_names_per_run: int = 100

    # Where the queue consumer moves a message whose user id is not a UUID
    # (app/queue_handler.py). Set by Terraform; unset locally.
    topic_run_dead_letter_queue_url: str | None = None

    aws_region: str = "us-east-1"
    # Nova Pro, not an OpenAI or Claude model: the GPT-6/GPT-5.6 families and every
    # Claude 5.x model are listed in this account's Bedrock catalogue but return
    # "not available for this account" when invoked, and Claude additionally needs
    # the Anthropic use-case form. Nova Pro was verified to return bare, parseable
    # JSON for both of this stack's prompts.
    #
    # The US cross-region inference profile, not the in-region model: twice the
    # in-region quota (ADR-0007). Bedrock may run a call in us-east-1, us-east-2
    # or us-west-2, so chunk text sent for naming can be processed in any of
    # them. The labeling role allows the profile and those three model ARNs.
    bedrock_labeling_model: str = "us.amazon.nova-pro-v1:0"
    # None omits the `temperature` parameter from the call entirely, which some
    # model families require - they reject any explicit value, including the default.
    bedrock_labeling_temperature: float | None = 0.1
    # A truncated response is invalid JSON, so this is a correctness setting, not
    # just a cost one; BedrockConverseAPI raises explicitly when it is hit.
    bedrock_labeling_max_tokens: int = 512

    @field_validator("bedrock_labeling_temperature", mode="before")
    @classmethod
    def _blank_env_var_means_default(cls, value: object) -> object:
        """Treat a blank numeric env var (e.g. `KEY=` in .env) as unset.

        A blank env var is a realistic deployment accident (a template
        placeholder left empty), not a real number, and pydantic won't
        coerce "" to an int/float on its own. Fall back to the field's
        documented None default rather than hard-failing Settings validation.
        """
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    llm_cluster_sample_size: int = 8
    llm_sample_max_chars: int = 700


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
