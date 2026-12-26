"""환경 변수를 읽고 검사한다. 오류 문구에는 변수 이름만 넣고 값은 넣지 않는다."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


class ConfigError(Exception):
    """환경 변수가 없거나 형식이 틀렸을 때 발생한다."""


@dataclass(frozen=True)
class ModelConfig:
    base_url: str
    model: str
    # repr=False: 객체를 출력하거나 기록해도 Key가 나오지 않게 한다.
    api_key: str = field(repr=False)


@dataclass(frozen=True)
class EmbeddingConfig:
    model: str
    # None이면 임베딩 비교를 건너뛴다.
    compare_model: str | None


def load_env_file() -> None:
    # utf-8-sig: Windows 메모장이 파일 앞에 붙이는 BOM을 무시한다.
    load_dotenv(ROOT / ".env", encoding="utf-8-sig")


def read(name: str) -> str:
    return os.environ.get(name, "").strip()


def require(name: str) -> str:
    value = read(name)
    if not value:
        raise ConfigError(f"{name} 값이 비어 있습니다. .env를 확인하세요.")
    return value


def load_model_config(role: str) -> ModelConfig:
    """role은 ANSWER, JUDGE 같은 변수 이름의 앞부분이다. 엘리스는 모델마다 주소가 달라 따로 읽는다."""
    base_url = require(f"{role}_BASE_URL").rstrip("/")
    if not (base_url.startswith("https://") and base_url.endswith("/v1")):
        raise ConfigError(f"{role}_BASE_URL은 https://로 시작하고 /v1로 끝나야 합니다.")

    api_key = require("ELICE_API_KEY")
    # 잘못된 문자가 있으면 HTTP 라이브러리의 오류 문구에 Key가 섞일 수 있어 먼저 막는다.
    if not api_key.isascii() or any(char.isspace() for char in api_key):
        raise ConfigError("ELICE_API_KEY에 공백이나 한글이 있습니다. Key만 넣으세요.")

    return ModelConfig(base_url=base_url, model=require(f"{role}_MODEL"), api_key=api_key)


def load_compare_config(role: str) -> ModelConfig | None:
    """비교 후보를 읽는다. 주소와 모델이 모두 비어 있으면 None을 돌려준다."""
    names = [f"COMPARE_{role}_BASE_URL", f"COMPARE_{role}_MODEL"]
    missing = [name for name in names if not read(name)]
    if len(missing) == len(names):
        return None
    # 하나만 있으면 입력 실수다. 조용히 건너뛰면 비교가 빠진 것을 모를 수 있어 오류로 알린다.
    if missing:
        raise ConfigError(f"{missing[0]} 값이 비어 있습니다. {names[0]}과 {names[1]}은 둘 다 채우거나 둘 다 비우세요.")
    return load_model_config(f"COMPARE_{role}")


def load_embedding_config() -> EmbeddingConfig:
    return EmbeddingConfig(
        model=require("EMBEDDING_MODEL"),
        compare_model=read("COMPARE_EMBEDDING_MODEL") or None,
    )
