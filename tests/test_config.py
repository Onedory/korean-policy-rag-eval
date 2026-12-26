import pytest

from app.config import ConfigError, load_compare_config, load_embedding_config, load_model_config

SECRET = "secret-key-123"


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("ELICE_API_KEY", SECRET)
    monkeypatch.setenv("ANSWER_BASE_URL", "https://mlapi.run/abc/v1/")
    monkeypatch.setenv("ANSWER_MODEL", "test-model")
    monkeypatch.setenv("COMPARE_ANSWER_BASE_URL", "")
    monkeypatch.setenv("COMPARE_ANSWER_MODEL", "")
    return monkeypatch


def test_load_model_config(env):
    config = load_model_config("ANSWER")
    assert (config.base_url, config.model) == ("https://mlapi.run/abc/v1", "test-model")
    assert SECRET not in repr(config)


def test_missing_value_names_the_variable(env):
    env.setenv("ANSWER_MODEL", " ")
    with pytest.raises(ConfigError, match="ANSWER_MODEL"):
        load_model_config("ANSWER")


@pytest.mark.parametrize("url", ["http://mlapi.run/abc/v1", "https://mlapi.run/abc/v1/chat/completions"])
def test_wrong_base_url_is_rejected(env, url):
    env.setenv("ANSWER_BASE_URL", url)
    with pytest.raises(ConfigError, match="ANSWER_BASE_URL"):
        load_model_config("ANSWER")


@pytest.mark.parametrize("key", [f"Bearer {SECRET}", f"{SECRET}키"])
def test_malformed_key_is_rejected_without_showing_it(env, key):
    env.setenv("ELICE_API_KEY", key)
    with pytest.raises(ConfigError) as error:
        load_model_config("ANSWER")
    assert SECRET not in str(error.value)


def test_empty_compare_config_is_none(env):
    assert load_compare_config("ANSWER") is None
    # .env에 변수를 아예 추가하지 않은 경우도 같다.
    env.delenv("COMPARE_ANSWER_BASE_URL")
    env.delenv("COMPARE_ANSWER_MODEL")
    assert load_compare_config("ANSWER") is None


def test_full_compare_config_is_loaded(env):
    env.setenv("COMPARE_ANSWER_BASE_URL", "https://mlapi.run/def/v1")
    env.setenv("COMPARE_ANSWER_MODEL", "other-model")
    config = load_compare_config("ANSWER")
    assert (config.base_url, config.model) == ("https://mlapi.run/def/v1", "other-model")


@pytest.mark.parametrize(
    ("filled", "value", "missing"),
    [
        ("COMPARE_ANSWER_BASE_URL", "https://mlapi.run/def/v1", "COMPARE_ANSWER_MODEL"),
        ("COMPARE_ANSWER_MODEL", "other-model", "COMPARE_ANSWER_BASE_URL"),
    ],
)
def test_half_filled_compare_config_names_the_missing_variable(env, filled, value, missing):
    env.setenv(filled, value)
    with pytest.raises(ConfigError, match=f"^{missing} 값이 비어"):
        load_compare_config("ANSWER")


def test_embedding_config(env):
    env.setenv("EMBEDDING_MODEL", "main")
    env.setenv("COMPARE_EMBEDDING_MODEL", "other")
    assert load_embedding_config().compare_model == "other"

    env.setenv("COMPARE_EMBEDDING_MODEL", "")
    config = load_embedding_config()
    assert (config.model, config.compare_model) == ("main", None)

    env.setenv("EMBEDDING_MODEL", "")
    with pytest.raises(ConfigError, match="^EMBEDDING_MODEL"):
        load_embedding_config()
