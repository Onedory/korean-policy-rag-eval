"""청크 비교에 쓰는 자르기와 분량 맞추기를 확인한다. 임베딩 모델은 부르지 않는다."""

from evals import chunk_lab as lab
from rag.chunk import Chunk, chunk_all
from rag.collect import load_sources


def chunk(text):
    return Chunk("a#01", "a", "제목", "절", text, "", "")


def test_take_stops_before_budget():
    chunks = [chunk("가" * 40), chunk("나" * 40), chunk("다" * 40)]
    assert lab.take(chunks, 100) == chunks[:2]
    assert lab.take([chunk("가" * 200)], 100)  # 첫 청크는 길어도 담는다


def test_blind_cut_keeps_all_text():
    rows = load_sources()[:2]
    blind = lab.cut_blindly(rows, 300)
    assert all(len(piece.text) <= 300 for piece in blind)
    body = "".join(piece.text for piece in blind if piece.doc_id == rows[0]["doc_id"]).replace("\n", "")
    whole = "".join(c.text.split("\n", 1)[1] for c in chunk_all(rows[:1], max_chars=lab.HUGE)).replace("\n", "")
    assert body == whole


def test_default_size_is_unchanged():
    rows = load_sources()[:3]
    assert chunk_all(rows) == chunk_all(rows, max_chars=900)
