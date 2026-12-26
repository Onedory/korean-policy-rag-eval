import json

import pytest

from evals import dataset as d

QUOTE = {"doc_id": "722-3-1-3", "quote": "거리가 25킬로미터 이상일 것"}


@pytest.fixture(scope="module")
def corpus():
    return d.Corpus()


def make_item(**values) -> d.Item:
    item = {
        "id": "G001",
        "split": "dev",
        "type": "fact",
        "question": "얼마나 멀어야 해요?",
        "expected_action": "answer",
        "evidence": [QUOTE],
        "criteria": [{"id": "G001-C1", "text": "가"}, {"id": "G001-C2", "text": "나"}],
        "origin": "manual",
        "author": "본인",
        "reviewed": True,
    }
    return d.Item.model_validate({**item, **values})


def test_valid_item_has_no_problem(corpus):
    assert d.check_item(make_item(), corpus) == []


@pytest.mark.parametrize(
    "changed",
    [
        {"question": " "},
        {"type": "unknown"},
        {"expected_action": "clarify", "evidence": []},
        {"evidence": []},
        {"evidence": [{"doc_id": "없는문서", "quote": "거리"}]},
        {"evidence": [{**QUOTE, "quote": "거리가 30킬로미터 이상일 것"}]},
        {"evidence": [{**QUOTE, "quote": " "}]},
        {"criteria": [{"id": "G001-C1", "text": "하나뿐"}]},
        {"criteria": [{"id": "G001-C1", "text": "가"}, {"id": "G002-C2", "text": "나"}]},
        {"author": " "},
        {"type": "false_premise"},  # 전제를 바로잡는다는 기준이 없음
        {"criteria": [{"id": f"G001-C{n}", "text": f"{n}번을 묻는다"} for n in (1, 2, 3)]},
    ],
)
def test_each_mistake_is_found(corpus, changed):
    assert len(d.check_item(make_item(**changed), corpus)) >= 1


def test_quote_across_chunks_is_rejected(corpus):
    # 두 소제목에 걸친 구절은 원문에는 이어져 있지만 한 청크에는 없다.
    raw = corpus._raw["722-3-1-3"]
    start = raw.index("○광역구직활동비의산정")
    crossing = d.Evidence(doc_id="722-3-1-3", quote=raw[start - 10 : start + 15])
    assert "한 청크 안에" in corpus.find_problem(crossing)


def test_table_quote_ignores_cell_separator(corpus):
    evidence = d.Evidence(doc_id="722-2-3-1", quote="50세 미만 | 120일 | 150일")
    assert corpus.find_problem(evidence) is None


def test_duplicate_question_ignores_spaces():
    items = [make_item(), make_item(id="G002", question="얼마나  멀어야해요?")]
    assert d.check_duplicates(items) == ["중복된 질문: 얼마나멀어야해요?"]


def test_plan_adds_up_to_100():
    def total(position, value):
        return sum(count for key, count in d.QUOTA.items() if key[position] == value)

    assert [total(0, split) for split in ("dev", "test")] == [30, 70]
    assert [total(1, kind) for kind in d.EXPECTED_ACTION] == [11, 20, 11, 14, 8, 18, 18]
    assert [total(2, origin) for origin in d.ORIGINS] == [50, 25, 25]


def test_count_tells_which_cell_is_short():
    problems = d.check_counts([make_item()])
    assert "dev fact manual: 0/1개" not in problems
    assert "dev reasoning manual: 0/2개" in problems


def test_coverage_counts_only_document_items(corpus):
    assert len(corpus.topic_docs) == 22
    assert QUOTE["doc_id"] in d.check_coverage([make_item()], corpus)
    assert QUOTE["doc_id"] not in d.check_coverage([make_item(origin="document")], corpus)


def test_unreviewed_items_are_reported(corpus):
    assert d.check_all([make_item(reviewed=False)], corpus)["검수 전 문항"] == ["G001"]


def test_broken_line_tells_where(tmp_path):
    path = tmp_path / "gold.jsonl"
    good = json.dumps(make_item().model_dump(), ensure_ascii=False)
    path.write_text(f'{good}\n{{"id": "G002"}}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="2번째 줄"):
        d.load_items(path)


def test_current_files_have_no_mistake(corpus):
    """작성 중이라 개수가 모자라거나 검수 전일 수는 있어도, 틀린 문항은 없어야 한다."""
    assert d.check_all(d.load_items(d.GOLD_PATH), corpus)["고칠 것"] == []
