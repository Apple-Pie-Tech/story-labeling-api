from app.config import Settings


def test_cluster_settings_parse_from_env(monkeypatch):
    monkeypatch.setenv("CLUSTER_DISTANCE_THRESHOLD", "0.7")
    monkeypatch.setenv("CLUSTER_MIN_SIZE", "4")

    settings = Settings()

    assert settings.cluster_distance_threshold == 0.7
    assert settings.cluster_min_size == 4


def test_blank_bedrock_labeling_temperature_means_omit(monkeypatch):
    """A blank BEDROCK_LABELING_TEMPERATURE (e.g. `KEY=` in .env) must not

    crash Settings validation; it should fall back to None, the value that
    tells the labeler to omit the parameter entirely."""
    monkeypatch.setenv("BEDROCK_LABELING_TEMPERATURE", "")

    settings = Settings()

    assert settings.bedrock_labeling_temperature is None


def test_bedrock_labeling_temperature_valid_value_still_parses(monkeypatch):
    monkeypatch.setenv("BEDROCK_LABELING_TEMPERATURE", "0.7")

    settings = Settings()

    assert settings.bedrock_labeling_temperature == 0.7


def test_the_chunk_ceiling_defaults_to_the_value_measured_on_the_2048_mb_lambda() -> None:
    assert Settings(_env_file=None).clustering_chunk_ceiling == 7500
