"""가짜 임베딩으로 색인과 검색을 확인한다. 실제 모델은 내려받지 않는다."""

import numpy as np
import pytest

from rag.chunk import Chunk
from rag.index import build_index, index_path, load_index, normalize, save_index
from rag.retrieve import Retriever

WORDS = ["실업", "이주비", "상병"]


class FakeEmbedder:
    name, revision, prompts = "org/fake", "abc123", {"query": "q: "}

    def embed_documents(self, texts):
        vectors = np.array([[text.count(word) + 0.01 for word in WORDS] for text in texts], dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def embed_query(self, text):
        return self.embed_documents([text])


def make_chunks(*texts):
    return [Chunk(f"d#{i:02d}", "d", "제목", "소제목", text, "u", "2026-11-30") for i, text in enumerate(texts, 1)]


def search_ids(retriever, question, k=5):
    return [hit.chunk.chunk_id for hit in retriever.search(question, k)]


def test_most_similar_chunk_comes_first():
    index = build_index(make_chunks("실업 신고", "이주비 지급", "상병 급여"), FakeEmbedder())
    hits = Retriever(index, FakeEmbedder()).search("이주비 얼마", k=2)
    assert [hit.chunk.chunk_id for hit in hits][0] == "d#02"
    assert len(hits) == 2
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert hits[0].score >= hits[1].score


def test_ties_keep_document_order_every_time():
    index = build_index(make_chunks(*["실업"] * 20), FakeEmbedder())
    retriever = Retriever(index, FakeEmbedder())
    expected = [f"d#{i:02d}" for i in range(1, 6)]
    assert all(search_ids(retriever, "실업") == expected for _ in range(3))


def test_saved_index_gives_same_result_even_in_korean_path(tmp_path):
    index = build_index(make_chunks("실업\n둘째 줄", "이주비\u2028특수 줄바꿈"), FakeEmbedder())
    folder = index_path("org/fake", tmp_path / "원도리")
    save_index(index, folder)
    loaded = load_index(folder)

    assert folder.name == "org--fake"
    assert loaded.chunks == index.chunks
    assert loaded.meta == {
        "model": "org/fake",
        "revision": "abc123",
        "prompts": {"query": "q: "},
        "dimension": 3,
        "chunk_count": 2,
    }
    question = "실업"
    assert Retriever(loaded, FakeEmbedder()).search(question) == Retriever(index, FakeEmbedder()).search(question)


def test_normalize_fixes_length_without_changing_input():
    vectors = np.array([[3.0, 4.0], [1.0007, 0.0]], dtype=np.float32)
    result = normalize(vectors)
    assert np.linalg.norm(result, axis=1) == pytest.approx([1.0, 1.0], abs=1e-6)
    assert vectors[0].tolist() == [3.0, 4.0]


def test_missing_index_tells_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="rag.ingest"):
        load_index(tmp_path)
