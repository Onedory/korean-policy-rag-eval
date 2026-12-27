from evals.dataset import Item
from evals.search_depth import evidence_ranks
from rag.chunk import Chunk


def test_ranks_start_at_one_and_missing_is_none():
    chunks = [Chunk(f"d#{n}", "d", "", "", f"제목\n근거{n}", "u", "2026-11-30") for n in (1, 2, 3)]
    item = Item(
        id="G001",
        split="dev",
        type="fact",
        question="질문",
        expected_action="answer",
        evidence=[{"doc_id": "d", "quote": quote} for quote in ("근거3", "없는 구절")],
        criteria=[],
        origin="manual",
        author="본인",
        reviewed=True,
    )
    assert evidence_ranks(item, chunks) == [3, None]
