"""가짜 모델과 임베딩으로 목차 검색을 확인한다. 실제 API는 호출하지 않는다."""

import json

import httpx
import pytest

from app.config import ModelConfig
from rag.chunk import Chunk
from rag.generate import make_retriever
from rag.llm import LLMClient, LLMError
from rag.retrieve import Hit, SearchResult
from rag.toc import TOC_TOP_K, TocRetriever, put_first, table_of_contents

SECTIONS = ["요건", "신고", "신고", "금액"]
CHUNKS = [Chunk(f"d#{n}", "d", "구직급여", path, f"제목\n본문{n}", "u", "") for n, path in enumerate(SECTIONS, 1)]
CHUNKS += [Chunk(f"e#{n}", "e", "이주비", f"절{n}", f"제목\n본문{n}", "u", "") for n in range(1, 11)]
TOC = table_of_contents(CHUNKS)


class FakeRetriever:
    """금액, 신고2, 신고1 순으로 비슷하다고 답한다."""

    chunks = CHUNKS
    meta = {"model": "emb"}

    def search(self, question, k):
        order = [3, 2, 1, 0, *range(4, len(CHUNKS))]
        return [Hit(CHUNKS[n], 1 / (rank + 1)) for rank, n in enumerate(order)][:k]


def make_client(reply):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        if isinstance(reply, int):
            return httpx.Response(reply, text="error")
        content = json.dumps({"sections": reply})
        return httpx.Response(200, json={"model": "m", "choices": [{"message": {"content": content}}]})

    return LLMClient(ModelConfig("https://test/v1", "asked", "key"), httpx.MockTransport(handler)), requests


def ids(hits):
    return [hit.chunk.chunk_id for hit in hits]


def test_toc_lists_each_section_once_in_order():
    assert TOC[:4] == ["구직급여 > 요건", "구직급여 > 신고", "구직급여 > 금액", "이주비 > 절1"]


def test_chosen_sections_come_first_and_rest_keeps_embedding_order():
    hits = FakeRetriever().search("질문", len(CHUNKS))
    # 1번(요건), 2번(신고) 순으로 고르면, 신고 안에서는 임베딩 순위를 따른다.
    assert ids(put_first(hits, TOC, [1, 2]))[:4] == ["d#1", "d#3", "d#2", "d#4"]
    assert len(put_first(hits, TOC, [1, 2])) == len(CHUNKS)


@pytest.mark.parametrize("numbers", [[], [0, -1, 999]])
def test_wrong_or_empty_numbers_fall_back_to_embedding_order(numbers):
    hits = FakeRetriever().search("질문", len(CHUNKS))
    assert put_first(hits, TOC, numbers) == hits


def test_repeated_number_is_used_once():
    hits = FakeRetriever().search("질문", len(CHUNKS))
    assert len(put_first(hits, TOC, [1, 1])) == len(CHUNKS)


def test_find_returns_top_10_and_keeps_response():
    client, requests = make_client([1])
    found = TocRetriever(FakeRetriever(), client, "안내").find("정년퇴직했어요")
    assert ids(found.hits)[0] == "d#1" and len(found.hits) == TOC_TOP_K
    assert len(found.llm_responses) == 1
    content = requests[0]["messages"][1]["content"]
    assert "2. 구직급여 > 신고" in content and "정년퇴직했어요" in content


def test_model_error_is_not_hidden():
    client, _ = make_client(500)
    with pytest.raises(LLMError):
        TocRetriever(FakeRetriever(), client, "안내").find("질문")


def test_search_versions():
    base = FakeRetriever()
    client, _ = make_client([1])
    assert make_retriever("v1", base, client) is base
    assert isinstance(make_retriever("v2", base, client).find("질문"), SearchResult)
    with pytest.raises(ValueError):
        make_retriever("v9", base, client)
