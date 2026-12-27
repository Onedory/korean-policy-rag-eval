from evals import label_check as lc
from evals.dataset import NEW_PATH, Item, load_items
from evals.new_questions import CARDS
from rag.chunk import Chunk


def make_item(action: str = "answer") -> Item:
    quote = [{"doc_id": "d1", "quote": "25킬로미터 이상"}] if action == "answer" else []
    return Item(
        id="G101",
        split="test2",
        type="fact" if action == "answer" else "ambiguous",
        question="얼마나 멀어야 해요?",
        expected_action=action,
        evidence=quote,
        criteria=[{"id": "G101-C1", "text": "거리를 말한다"}, {"id": "G101-C2", "text": "기한을 말한다"}],
        origin="consult",
        author="Claude",
        reviewed=False,
    )


def test_evidence_chunk_is_found_without_spaces():
    empty = {name: "" for name in Chunk.__dataclass_fields__}
    chunk = Chunk(**empty | {"doc_id": "d1", "text": "거리가 25 킬로미터 이상일 것"})
    other = Chunk(**empty | {"doc_id": "d2", "text": chunk.text})
    assert lc.is_evidence(make_item(), chunk)
    assert not lc.is_evidence(make_item(), other)


def test_doubts_show_only_disagreement():
    results = {
        ("G101-action", 1): {"action": "clarify", "reason": "사정을 모름"},
        ("G101-criteria", 1): {"checks": [{"verdict": "예", "reason": ""}, {"verdict": "아니오", "reason": "문서에 없음"}]},
    }
    doubts = lc.find_doubts(make_item(), results)
    assert len(doubts) == 2
    assert "모델 clarify" in doubts[0] and "기한을 말한다" in doubts[1]


def test_missing_check_is_a_doubt():
    results = {
        ("G101-action", 1): {"action": "answer", "reason": ""},
        ("G101-criteria", 1): {"checks": [{"verdict": "예", "reason": ""}]},
    }
    assert lc.find_doubts(make_item(), results) == ["모델이 기준 수만큼 판정하지 않음"]


def test_only_answer_items_get_criteria_check():
    items = [make_item(), make_item("clarify").model_copy(update={"id": "G102"})]
    tasks = lc.make_tasks(None, items, {"G101": "문서", "G102": "문서"})
    assert list(tasks) == ["G101-action", "G101-criteria", "G102-action"]


def test_new_test_follows_the_plan():
    items = load_items(NEW_PATH)
    actions = [item.expected_action for item in items]
    assert {action: actions.count(action) for action in set(actions)} == {"answer": 30, "clarify": 20, "insufficient": 10}
    assert {item.origin for item in items} == {"consult", "synthetic"}
    assert len({situation for situation, _ in CARDS}) == len(CARDS)
