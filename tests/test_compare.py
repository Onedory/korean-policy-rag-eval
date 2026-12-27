"""손으로 계산할 수 있는 작은 예로 전후 비교를 확인한다."""

from types import SimpleNamespace

import pytest

from evals import compare as c


def row(item_id, action, expected="answer", criteria=None):
    item = SimpleNamespace(id=item_id, expected_action=expected, type="ambiguous" if expected == "clarify" else "fact")
    judged = criteria is not None
    values = {"judged": judged, "criteria_rate": criteria, "support_rate": None}
    return {"item": item, "answered": True, "action": action, **values}


def test_repeats_are_averaged_per_item():
    rows = [row("a", "answer"), row("a", "clarify"), row("a", "answer"), row("b", "clarify", "clarify")]
    assert c.action_scores(rows) == {"a": pytest.approx(2 / 3), "b": 1.0}


def test_failed_answers_are_left_out():
    failed = {"item": SimpleNamespace(id="a", expected_action="answer"), "answered": False, "judged": False}
    assert c.action_scores([failed]) == {}


def test_only_items_scored_on_both_sides_are_compared():
    result = c.compare_scores({"a": 0.0, "b": 1.0, "c": 1.0}, {"a": 1.0, "b": 0.5, "d": 1.0})
    assert (result["count"], result["before"], result["after"]) == (2, 0.5, 0.75)
    assert (result["better"], result["worse"]) == (["a"], ["b"])


def test_bootstrap_interval():
    assert c.bootstrap_interval([]) is None
    assert c.bootstrap_interval([0.5] * 10) == (0.5, 0.5)
    low, high = c.bootstrap_interval([1.0, 0.0, 0.0, -1.0] * 5)
    assert low < 0 < high
    assert c.bootstrap_interval([1.0, 0.0]) == c.bootstrap_interval([1.0, 0.0])


@pytest.mark.parametrize(("better", "worse", "p"), [(0, 0, 1.0), (5, 0, 0.0625), (6, 0, 0.03125), (1, 1, 1.0)])
def test_mcnemar_exact(better, worse, p):
    assert c.mcnemar(better, worse) == pytest.approx(p)


def test_majority_change():
    before, after = {"a": 1 / 3, "b": 1.0, "c": 2 / 3}, {"a": 2 / 3, "b": 0.0, "c": 1.0}
    assert c.majority_change(before, after) == (1, 1)


def meta(prompt="v1", judge="jud", gold="1"):
    return {
        "run_id": f"run-{prompt}",
        "files": {"data/gold/gold.jsonl": gold, f"prompts/answer_{prompt}.md": prompt},
        "models": {"answer": "ans", "judge": judge},
        "settings": {"split": "dev", "search": "v2", "prompt": prompt, "repeat": 1},
    }


def test_different_conditions_are_refused():
    c.check_comparable(meta("v1"), meta("v2"))
    for other in (meta("v2", judge="x"), meta("v2", gold="2")):
        with pytest.raises(ValueError, match="비교할 수 없습니다"):
            c.check_comparable(meta("v1"), other)


def test_report_shows_changes():
    before = [row("a", "clarify", criteria=0.5), row("b", "clarify", "clarify", criteria=1.0)]
    after = [row("a", "answer", criteria=1.0), row("b", "clarify", "clarify", criteria=1.0)]
    report = c.write_comparison((meta("v1"), [], before), (meta("v2"), [], after))
    assert "| 전체 | 2 | 0.500 | 1.000 | +0.500 |" in report
    assert "- 좋아진 문항: a" in report
    assert "| 전체 | 1 | 0 | 1.000 |" in report


@pytest.mark.parametrize("weights", c.WEIGHTINGS.values())
def test_weights_add_up_to_one(weights):
    assert sum(weights.values()) == pytest.approx(1)


def test_weighted_difference_ignores_group_size():
    by_type = {"fact": [1.0, 1.0, 1.0], "ambiguous": [0.0]}
    assert c.weighted_difference(by_type, {"fact": 0.5, "ambiguous": 0.5}) == (0.5, 0.5, 0.5)


def test_missing_type_is_not_scored_as_zero():
    rows = [row("a", "answer", criteria=1.0)]
    assert all(line.endswith("| N/A | N/A |") for line in c.weighting_lines(rows, rows)[4:-1])
