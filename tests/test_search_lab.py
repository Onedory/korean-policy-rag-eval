"""가짜 모델로 검색 실험의 입력과 이어 하기를 확인한다. 실제 API는 호출하지 않는다."""

import json

import httpx

from app.config import ModelConfig
from evals import search_lab as s
from evals.dataset import Item
from rag.chunk import Chunk
from rag.llm import LLMClient
from rag.retrieve import Hit

CHUNKS = [Chunk(f"d#{n}", "d", "이주비", path, f"제목\n본문{n}", "u", "") for n, path in enumerate(("신청", "신청", "금액"), 1)]
ITEM = Item(
    id="G001",
    split="dev",
    type="fact",
    question="언제까지 내요?",
    expected_action="answer",
    evidence=[{"doc_id": "d", "quote": "본문1"}],
    criteria=[],
    origin="manual",
    author="본인",
    reviewed=True,
)
OUTPUTS = {"Sections": {"sections": [1]}, "Queries": {"queries": ["a"]}, "Passage": {"passage": "b"}, "Numbers": {"numbers": [2]}}


class FakeRetriever:
    """"본문3"을 찾으면 셋째 청크가 맨 앞에 오고, 다른 말이면 원래 순서다."""

    chunks = CHUNKS

    def search(self, question, k):
        order = [2, 0, 1] if question == "본문3" else [0, 1, 2]
        return [Hit(CHUNKS[n], 1.0) for n in order][:k]


def make_client(fail_first=False):
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        if fail_first and len(requests) == 1:
            return httpx.Response(500, text="error")
        content = json.dumps(OUTPUTS[body["response_format"]["json_schema"]["name"]])
        return httpx.Response(200, json={"model": "m", "choices": [{"message": {"content": content}}]})

    return LLMClient(ModelConfig("https://test/v1", "asked", "key"), httpx.MockTransport(handler)), requests


def test_collect_saves_and_retries_only_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "OUTPUT_PATH", tmp_path / "lab" / "llm.jsonl")
    toc = s.table_of_contents(CHUNKS)
    client, requests = make_client(fail_first=True)
    assert s.collect([ITEM], toc, FakeRetriever(), client) == 1
    assert len(requests) == 4
    assert "2. 이주비 > 금액" in requests[0]["messages"][1]["content"]
    # 정답이나 근거를 알려 주면 안 된다.
    assert "본문1" not in json.dumps(requests[:3], ensure_ascii=False)

    client, requests = make_client()
    assert s.collect([ITEM], toc, FakeRetriever(), client) == 0
    assert len(requests) == 1
    rows = s.read_lines(s.OUTPUT_PATH)
    assert rows[-1]["method"] == "toc" and rows[-1]["output"] == {"sections": [1]}
    assert next(row for row in rows if row["method"] == "select")["candidates"] == ["d#1", "d#2", "d#3"]


def test_each_method_ranks_as_described():
    toc = s.table_of_contents(CHUNKS)

    def ids(method, output):
        return [chunk.chunk_id for chunk in s.rank_by_method(ITEM, method, output, toc, FakeRetriever())]

    assert ids("base", {}) == ["d#1", "d#2", "d#3"]
    assert ids("toc", {"sections": [2]}) == ["d#3", "d#1", "d#2"]
    assert ids("select", {"numbers": [3, 99]}) == ["d#3", "d#1", "d#2"]
    assert ids("passage", {"passage": "본문3"}) == ["d#1", "d#3", "d#2"]  # 두 순위에서 고루 앞인 것이 먼저
    assert ids("terms", {"queries": ["본문3", "본문3"]})[0] == "d#3"


def test_comparison_reports_missing_output():
    rows = [{"method": "toc", "id": "G001", "error": None, "output": {"sections": [1]}}]
    text = s.compare([ITEM], s.table_of_contents(CHUNKS), FakeRetriever(), rows)
    assert "| 목차 보고 고르기 | 1 | 1.000 | 1.000 | 1.000 | 0 |" in text
    assert "| 용어 바꾸기 | 1 | 1.000 | 1.000 | 1.000 | 1 |" in text
