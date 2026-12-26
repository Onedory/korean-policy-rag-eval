"""가짜 검색 결과로 비교 규칙과 리포트를 확인한다. 실제 모델은 부르지 않는다."""

import json

import pytest

from evals import record
from evals import select_models as s
from evals.dataset import PLAN, Item
from rag.chunk import Chunk
from rag.retrieve import Hit

CHUNKS = [Chunk(f"d#{n}", "d", "제목", "소제목", f"제목\n근거{n}", "u", "2026-11-30") for n in range(1, 4)]


def make_item(number=1, **values):
    item = {
        "id": f"G{number:03d}",
        "split": "dev",
        "type": "fact",
        "question": f"질문 {number}",
        "expected_action": "answer",
        "evidence": [{"doc_id": "d", "quote": "근거1"}],
        "criteria": [],
        "origin": "manual",
        "author": "본인",
        "reviewed": True,
    }
    return Item.model_validate({**item, **values})


def make_result(model, scores, seconds=0.1, error=None):
    rows = [
        {"id": f"G{n:03d}", "recall": recall, "reciprocal_rank": rank, "seconds": seconds, "hits": []}
        for n, (recall, rank) in enumerate(scores, 1)
    ]
    return {"model": model, "index": {}, "error": error, "rows": [] if error else rows}


def make_dev():
    """계획과 개수가 같은 Dev 30개."""
    cells = [
        (kind, origin)
        for kind, counts in PLAN["dev"].items()
        for origin, count in zip(("manual", "document", "synthetic"), counts)
        for _ in range(count)
    ]
    items = []
    for number, (kind, origin) in enumerate(cells, 1):
        extra = {"evidence": []} if kind in ("ambiguous", "unanswerable") else {}
        items.append(make_item(number, type=kind, origin=origin, **extra))
    return items


@pytest.mark.parametrize(
    ("first", "second", "chosen", "reason"),
    [
        ([(1, 0.5)], [(0.5, 1)], "A", "Recall"),
        ([(0.5, 1)], [(1, 0.5)], "B", "Recall"),
        ([(1, 0.5)], [(1, 1)], "B", "MRR"),
        ([(1, 1)], [(1, 1)], "A", "같아"),
    ],
)
def test_rule_order(first, second, chosen, reason):
    result = s.choose(make_result("A", first), make_result("B", second))
    assert result[0] == chosen and reason in result[1]


def test_slow_or_broken_model_is_not_chosen():
    good, slow = make_result("B", [(0, 0)]), make_result("A", [(1, 1)], seconds=3.1)
    assert s.choose(slow, good)[0] == "B"
    assert s.choose(make_result("A", [], error="MemoryError"), good)[0] == "B"
    assert s.choose(make_result("A", [(0, 0)]), make_result("B", [], error="MemoryError"))[0] == "A"
    with pytest.raises(ValueError, match="모두 쓸 수 없습니다"):
        s.choose(slow, make_result("B", [], error="MemoryError"))


def test_only_reviewed_dev_items_with_evidence_are_used():
    dev, test_item = make_dev(), make_item(99, split="test")
    chosen = s.comparison_items([*dev, test_item])
    assert len(dev) == 30 and len(chosen) == 20
    assert all(item.split == "dev" and item.evidence for item in chosen)

    with pytest.raises(ValueError, match="검수 전 1개"):
        s.comparison_items([dev[0].model_copy(update={"reviewed": False}), *dev[1:]])
    with pytest.raises(ValueError, match="현재 29개"):
        s.comparison_items(dev[1:])


def test_measure_records_scores_and_hits():
    class FakeRetriever:
        meta = {"revision": "abc"}

        def search(self, question):
            return [Hit(CHUNKS[1], 0.9), Hit(CHUNKS[0], 0.8)]

    result = s.measure("A", [make_item()], load=lambda model: FakeRetriever())
    row = result["rows"][0]
    assert (row["recall"], row["reciprocal_rank"]) == (1.0, 0.5)
    assert [hit["chunk_id"] for hit in row["hits"]] == ["d#2", "d#1"]
    assert result["index"] == {"revision": "abc"}


def test_report_separates_copied_questions_and_lists_changes():
    items = [make_item(1), make_item(2, author="고용24 Q&A", origin="document")]
    results = [make_result("A", [(1, 1), (1, 1)]), make_result("B", [(0, 0), (1, 1)])]
    report = s.write_report({"run_id": "x", "results": results, "chosen": "A", "reason": "이유"}, items)
    assert "| 전체 | B | 2 | 0.500 | 0.500 |" in report
    assert "| 공식 Q&A 제외 | B | 1 | 0.000 | 0.000 |" in report
    assert "| G001 | 질문 1 | 1.00 | 0.00 |" in report


def test_report_shows_error_as_not_available():
    results = [make_result("A", [(1, 1)]), make_result("B", [], error="MemoryError: 부족")]
    report = s.write_report({"run_id": "x", "results": results, "chosen": "A", "reason": "이유"}, [make_item()])
    assert "| 전체 | B | 0 | N/A | N/A |" in report and "MemoryError" in report


def test_record_has_conditions_and_no_env_value(tmp_path, monkeypatch):
    monkeypatch.setenv("ELICE_API_KEY", "secret-value")
    run = record.conditions("embedding", [record.ROOT / "requirements.txt"])
    saved = record.save(run, tmp_path).read_text(encoding="utf-8")
    assert {"run_id", "started_at", "git_commit", "uncommitted_changes", "files", "packages"} <= set(json.loads(saved))
    assert "secret-value" not in saved
