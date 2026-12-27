"""답변 비교에 쓰는 저장된 검색 결과와 계산을 확인한다. 실제 API는 호출하지 않는다."""

import json

import httpx

from app.config import ModelConfig
from evals import answer_lab as lab
from rag.generate import Answerer, EvidenceFirstDraft
from rag.llm import LLMClient, LLMError


def make_client(reply, options=None):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        content = json.dumps(reply, ensure_ascii=False)
        return httpx.Response(200, json={"model": "m", "choices": [{"message": {"content": content}}]})

    return LLMClient(ModelConfig("https://t/v1", "m", "key"), httpx.MockTransport(handler), options), requests


def test_practice_uses_saved_search_results():
    items, hits, baseline = lab.load_practice()
    assert len(items) == len(baseline) == 100
    assert all(len(hits[item.question]) == 10 for item in items)


def test_v6_writes_evidence_before_message_and_sends_options():
    items, hits, _ = lab.load_practice()
    reply = {"action": "clarify", "missing_info": ["이유"], "citations": [], "message": "왜 그만두셨나요?"}
    client, requests = make_client(reply, {"reasoning_effort": "medium"})
    result = Answerer(lab.SavedRetriever(hits), client, "v6").answer(items[0].question)

    fields = list(requests[0]["response_format"]["json_schema"]["schema"]["properties"])
    assert fields == list(EvidenceFirstDraft.model_fields) == ["action", "missing_info", "citations", "message"]
    assert requests[0]["reasoning_effort"] == "medium"
    assert result.response.message == "왜 그만두셨나요?"


def test_failed_item_is_retried_later(tmp_path, monkeypatch):
    items, _, _ = lab.load_practice()
    broken = {items[1].id}

    def fake(item, answerer, judge):
        if item.id in broken:
            raise LLMError("오류")
        return {"criteria": []}

    monkeypatch.setattr(lab, "answer_and_judge", fake)
    path = tmp_path / "v4.jsonl"
    assert lab.run_variant(path, items[:3], None, None) == 1
    broken.clear()
    assert lab.run_variant(path, items[:3], None, None) == 0
    assert {key for key, _ in lab.read_latest(path)} == {item.id for item in items[:3]}
