"""재채점과 사용성 채점에 쓰는 표본과 계산을 확인한다. 모델은 부르지 않는다."""

from types import SimpleNamespace

import pytest

from evals import stability as s
from evals import usability as u


def label(number, human="예", kind="criterion"):
    return {"item_id": f"G{number:03}", "number": "0", "kind": kind, "answer": "답", "human": human}


def test_same_fifteen_criteria_are_picked_every_time():
    labels = [label(n, kind="claim" if n % 3 == 0 else "criterion") for n in range(60)]
    picked = s.pick_labels(labels)
    assert picked == s.pick_labels(labels)
    assert len({s.label_key(row) for row in picked}) == 15
    assert all(row["kind"] == "criterion" for row in picked)


def test_judge_rounds_are_saved_and_resumed(tmp_path):
    calls = []

    class FakeItem:
        criteria = ["기준"]

        def model_copy(self, update):
            return SimpleNamespace(**update)

    class FakeJudge:
        def judge(self, item, message, cited_texts):
            calls.append(item.criteria)
            return {"criteria": [{"verdict": "예"}], "llm_responses": []}

    for _ in range(2):
        s.run_judge(tmp_path, [label(1)], {"G001": FakeItem()}, FakeJudge())
    assert calls == [["기준"]] * 3


def test_stability_counts_only_unanimous_items():
    verdicts = {("G001-0", n): {"verdict": "예"} for n in (1, 2, 3)}
    verdicts |= {("G002-0", n): {"verdict": "예" if n < 3 else "아니오"} for n in (1, 2, 3)}
    report = s.write_stability([label(1), label(2)], verdicts)
    assert "2건 중 1건(50.0%)" in report and "미달" in report


def test_self_agreement_matches_by_item_not_by_order():
    first = [label(1, "예"), label(2, "아니오"), label(3, "예")]
    second = [label(3, "아니오"), label(2, "아니오"), label(1, "예")]
    report = s.write_self_agreement(first, second)
    assert "| 수용기준 | 2/3 |" in report
    assert "다르게 채점한 것: G003-0" in report


def answers(text):
    actions = ["answer"] * 8 + ["clarify"] * 3 + ["insufficient"] * 3
    return [
        {"item": SimpleNamespace(id=f"G{n}", question="질문", expected_action=action), "answered": True, "repeat": 1, "message": text}
        for n, action in enumerate(actions)
    ]


def test_usability_pairs_and_scores(tmp_path):
    lines = u.draw_pairs(answers("전"), answers("후"))
    assert len(lines) == 20
    assert {line["version"] for line in lines[::2]} == {"before", "after"}  # 앞뒤 순서가 섞인다
    assert all(a["item_id"] == b["item_id"] for a, b in zip(lines[::2], lines[1::2]))

    path = tmp_path / "usability.csv"
    u.write_pairs(path, lines)
    with pytest.raises(ValueError, match="덮어쓰지"):
        u.write_pairs(path, lines)
    with pytest.raises(ValueError, match="1, 2, 3만"):
        u.read_pairs(path)

    for line in lines:
        line |= {"easy": 3 if line["version"] == "after" else 2, "next_step": 2, "tone": 2}
    report = u.write_usability(lines)
    assert "| 이해하기 쉬움 | 2.000 | 3.000 | 10 | 0 | 0 |" in report
    assert "| 말투 | 2.000 | 2.000 | 0 | 10 | 0 |" in report
