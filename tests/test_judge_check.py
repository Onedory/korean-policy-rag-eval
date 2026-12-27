"""Judge 점검의 표본과 계산을 확인한다. 실제 API는 호출하지 않는다."""

import pytest

from evals import judge_check as check
from evals.dataset import GOLD_PATH, load_items
from rag.llm import LLMError


class FakeJudge:
    def __init__(self, verdicts):
        self.verdicts = verdicts

    def judge(self, item, message, cited_texts):
        assert item.criteria == [] and len(cited_texts) == 1
        return {"claims": [{"verdict": verdict} for verdict in self.verdicts], "llm_responses": []}


def test_altered_claims_match_human_labels():
    rows = check.read_altered()
    assert len(rows) == 24
    assert all(row["original"] == row["source"]["target"] and row["source"]["human"] == "예" for row in rows)
    assert all(row["altered"] != row["original"] and row["source"]["documents"] for row in rows)


@pytest.mark.parametrize(
    ("verdicts", "expected"), [(["예", "예"], "예"), (["예", "아니오"], "아니오"), ([], "아니오")]
)
def test_one_unsupported_claim_is_enough(verdicts, expected):
    item = load_items(GOLD_PATH)[0]
    assert check.all_supported(FakeJudge(verdicts), item, "문장", "문서")["verdict"] == expected


def test_finished_tasks_are_not_repeated(tmp_path):
    calls = []
    tasks = {"a": lambda: calls.append("a") or {"verdict": "예"}, "b": lambda: calls.append("b") or {"verdict": "예"}}
    check.run_tasks(tmp_path, {"a": tasks["a"]})
    check.run_tasks(tmp_path, tasks)
    assert calls == ["a", "b"]


def test_one_failure_does_not_lose_the_others(tmp_path):
    def fail():
        raise LLMError("형식 오류")

    tasks = {"bad": fail, "good": lambda: {"id": "G001-C1", "verdict": "예"}}
    assert check.run_tasks(tmp_path, tasks) == 1
    assert set(check.read_latest(tmp_path / "verdicts.jsonl")) == {("good", 1)}


def test_report_counts_caught_and_missed():
    altered = [
        {"change": "바꿈", "original": "참1", "altered": "거짓1"},
        {"change": "덧붙임", "original": "참2", "altered": "거짓2"},
    ]
    verdicts = {("current-original-0", 1): "예", ("current-original-1", 1): "예"}
    verdicts |= {("current-altered-0", 1): "아니오", ("current-altered-1", 1): "예"}
    verdicts = {key: {"verdict": value} for key, value in verdicts.items()}
    assert check.claim_lines("current", "모델", altered, verdicts) == ["| 모델 | 1/1 | 0/1 | 1/1 | 1/1 |"]
    assert check.missed_lines({"current": "모델"}, altered, verdicts) == ["- 모델, 놓친 거짓: 거짓2"]
