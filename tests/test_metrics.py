import pytest

from evals.dataset import Item
from evals.metrics import recall, reciprocal_rank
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


def test_item_without_evidence_is_not_scored():
    assert recall(make_item(), [A]) is None
    assert reciprocal_rank(make_item(), [A]) is None
