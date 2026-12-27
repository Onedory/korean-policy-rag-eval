import pytest

from evals.dataset import Item
from evals.metrics import (
    action_rate,
    average,
    cohen_kappa,
    confusion,
    context_precision,
    precision,
    recall,
    reciprocal_rank,
    yes_rate,
)
from rag.chunk import Chunk


def make_chunk(doc_id, text):
    return Chunk(f"{doc_id}#01", doc_id, "제목", "소제목", text, "u", "2026-11-30")


def make_item(*evidence):
    return Item(
        id="G001",
        split="dev",
        type="fact",
        question="언제까지 내요?",
        expected_action="answer" if evidence else "clarify",
        evidence=[{"doc_id": doc_id, "quote": quote} for doc_id, quote in evidence],
        criteria=[],
        origin="manual",
        author="본인",
        reviewed=True,
    )


A, B, OTHER = make_chunk("a", "14일 이내에\n제출"), make_chunk("b", "50세 | 240일"), make_chunk("c", "14일 이내에 제출")


def test_recall_is_share_of_found_evidence():
    item = make_item(("a", "14일 이내에 제출"), ("b", "50세 240일"))
    assert recall(item, [A, B]) == 1.0
    assert recall(item, [OTHER, B]) == 0.5  # 같은 문장이어도 다른 문서면 근거가 아니다
    assert recall(item, []) == 0.0


@pytest.mark.parametrize(("chunks", "expected"), [([A], 1.0), ([OTHER, B, A], 1 / 3), ([OTHER], 0.0)])
def test_reciprocal_rank_uses_first_evidence(chunks, expected):
    assert reciprocal_rank(make_item(("a", "14일 이내에 제출")), chunks) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [([A, B, OTHER], 1.0), ([A, OTHER, B], (1 + 2 / 3) / 2), ([OTHER, A], 1 / 2), ([OTHER], 0.0)],
)
def test_context_precision_rewards_evidence_on_top(chunks, expected):
    item = make_item(("a", "14일 이내에 제출"), ("b", "50세 240일"))
    assert context_precision(item, chunks) == pytest.approx(expected)


def test_item_without_evidence_is_not_scored():
    assert context_precision(make_item(), [A]) is None
    assert recall(make_item(), [A]) is None
    assert reciprocal_rank(make_item(), [A]) is None


# 답해야 할 4개 중 2개만 답했고, 되물을 2개 중 1개, 거부할 2개 중 2개를 맞혔다.
PAIRS = [
    ("answer", "answer"),
    ("answer", "answer"),
    ("answer", "clarify"),
    ("answer", "insufficient"),
    ("clarify", "clarify"),
    ("clarify", "answer"),
    ("insufficient", "insufficient"),
    ("insufficient", "insufficient"),
]


def test_action_metrics_match_hand_calculation():
    assert confusion(PAIRS)["answer"] == {"answer": 2, "clarify": 1, "insufficient": 1}
    assert precision(PAIRS, "clarify") == 1 / 2
    assert precision(PAIRS, "insufficient") == pytest.approx(2 / 3)
    assert action_rate(PAIRS, "clarify", "clarify") == 1 / 2  # Recall
    assert action_rate(PAIRS, "answer", "insufficient") == 1 / 4  # 과잉 거부율


def test_missing_values_are_not_zero():
    assert precision([("answer", "answer")], "clarify") is None
    assert action_rate([], "answer", "answer") is None
    assert yes_rate([]) is None
    assert average([None, None]) is None
    assert average([1.0, None, 0.0]) == 0.5


def test_kappa_known_value():
    # 50건 중 35건 일치. 우연히 일치할 확률은 0.5*0.6 + 0.5*0.4 = 0.5다.
    human = ["예"] * 25 + ["아니오"] * 25
    judge = ["예"] * 20 + ["아니오"] * 5 + ["예"] * 10 + ["아니오"] * 15
    assert cohen_kappa(human, judge) == pytest.approx(0.4)
    assert cohen_kappa(human, human) == 1.0
    assert cohen_kappa(["예"] * 5, ["예"] * 5) is None
    assert cohen_kappa([], []) is None
