"""고정하지 않았거나 고정한 뒤에 조건이 바뀌면 Test 실행이 막히는지 확인한다."""

import json

import pytest

from evals import freeze as f
from evals import run as r

INDEX_META = {"model": "emb", "revision": "abc"}
MODELS = {"answer": "ans", "judge": "jud", "embedding": "emb", "embedding_revision": "abc"}
SETTINGS = {"split": "test", "search": "v2", "prompt": "v1", "repeat": 3}


@pytest.fixture
def path(tmp_path):
    return tmp_path / "FROZEN.json"


def make_meta(answer="ans"):
    return r.make_meta(SETTINGS, answer, "jud", INDEX_META)


def test_test_split_is_refused_before_freeze(path):
    with pytest.raises(ValueError, match="고정하지 않아"):
        f.check_frozen(make_meta(), path)


def test_same_conditions_pass_after_freeze(path):
    f.freeze(MODELS, path)
    f.check_frozen(make_meta(), path)


def test_changed_model_or_file_is_refused(path):
    f.freeze(MODELS, path)
    with pytest.raises(ValueError, match="answer"):
        f.check_frozen(make_meta(answer="other"), path)
    frozen = json.loads(path.read_text(encoding="utf-8"))
    frozen["files"]["prompts/answer_v1.md"] = "다른 해시"
    path.write_text(json.dumps(frozen), encoding="utf-8")
    with pytest.raises(ValueError, match="answer_v1.md"):
        f.check_frozen(make_meta(), path)


def test_freeze_does_not_overwrite(path):
    f.freeze(MODELS, path)
    with pytest.raises(ValueError, match="이미 고정"):
        f.freeze(MODELS, path)


def test_every_answer_prompt_is_frozen():
    names = {file.name for file in f.frozen_files()}
    assert {"gold.jsonl", "answer_v1.md", "answer_v2.md", "search_toc.md", "judge_claims.md"} <= names
