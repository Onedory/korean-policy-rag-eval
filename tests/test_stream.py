"""스트리밍 답변을 확인한다. 인용 검사 전에 글이 나가지 않는 것이 핵심이다. 실제 API는 호출하지 않는다."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import ModelConfig
from app.main import app, get_answerer
from rag.generate import FALLBACK_MESSAGE, Answerer
from rag.llm import LLMClient, LLMError
from tests.test_generate import FakeRetriever

GOOD = {
    "action": "answer",
    "missing_info": [],
    "citations": [{"chunk_id": "a#01", "quote": "14일 이내에 제출해야 합니다."}],
    "message": '14일 안에 "꼭"\n내세요. 😀',
}
FAKE_QUOTE = GOOD | {"citations": [{"chunk_id": "a#01", "quote": "30일 이내에"}]}


def to_sse(text, size=3):
    pieces = [{"model": "served", "choices": [{"delta": {"content": text[i : i + size]}}]} for i in range(0, len(text), size)]
    lines = [f"data: {json.dumps(piece)}" for piece in [*pieces, {"choices": [], "usage": {}}]]
    return "\n\n".join([*lines, "data: [DONE]", ""])


def make_answerer(*replies, version="v6"):
    """replies를 순서대로 보내는 모델을 연결한다. 숫자는 HTTP 오류, 글자열은 그대로 보낼 글이다."""
    requests, queue = [], list(replies)

    def handler(request):
        requests.append(json.loads(request.content))
        reply = queue.pop(0)
        if isinstance(reply, int):
            return httpx.Response(reply, text="내부 정보")
        return httpx.Response(200, text=to_sse(reply if isinstance(reply, str) else json.dumps(reply)))

    client = LLMClient(ModelConfig("https://test/v1", "asked", "key"), httpx.MockTransport(handler))
    return Answerer(FakeRetriever(), client, version), requests


def names(events):
    """이어지는 delta는 하나로 줄인다."""
    found = [name for name, _ in events]
    return [name for i, name in enumerate(found) if i == 0 or name != found[i - 1]]


def text_of(events):
    return "".join(data["text"] for name, data in events if name == "delta")


def test_sources_come_before_text_and_done_has_everything():
    answerer, requests = make_answerer(GOOD)
    events = list(answerer.stream("언제까지 내요?"))

    assert requests[0]["stream"] is True
    assert names(events) == ["status", "sources", "delta", "done"]
    sources, done = dict(events)["sources"], dict(events)["done"]
    assert sources["citations"][0]["url"] == "url-a"
    assert text_of(events) == done["message"] == GOOD["message"]
    assert len([name for name, _ in events if name == "delta"]) > 3
    assert (done["citations"], done["meta"]["model"]) == (sources["citations"], "served")


def test_fake_quote_is_rejected_before_any_text():
    answerer, requests = make_answerer(FAKE_QUOTE, GOOD)
    events = list(answerer.stream("언제까지 내요?"))
    assert len(requests) == 2
    assert names(events) == ["status", "sources", "delta", "done"]
    assert text_of(events) == GOOD["message"]


def test_two_fake_quotes_become_insufficient():
    answerer, _ = make_answerer(FAKE_QUOTE, FAKE_QUOTE)
    events = list(answerer.stream("언제까지 내요?"))
    assert dict(events)["done"]["action"] == "insufficient"
    assert text_of(events) == FALLBACK_MESSAGE


@pytest.mark.parametrize("citations", [GOOD["citations"], FAKE_QUOTE["citations"]])
def test_wrong_order_waits_until_citations_arrive(citations):
    """모델이 글을 먼저 쓰면 인용이 올 때까지 글을 보내지 않는다."""
    reversed_order = {"message": "먼저 쓴 글", "action": "answer", "missing_info": [], "citations": citations}
    answerer, _ = make_answerer(reversed_order, GOOD)
    text = text_of(list(answerer.stream("언제까지 내요?")))
    assert text == ("먼저 쓴 글" if citations == GOOD["citations"] else GOOD["message"])


def test_cut_off_text_is_an_error_not_an_answer():
    answerer, _ = make_answerer(json.dumps(GOOD, ensure_ascii=False)[:-8])
    with pytest.raises(LLMError):
        list(answerer.stream("언제까지 내요?"))


def test_message_first_prompt_cannot_stream():
    answerer, requests = make_answerer(GOOD, version="v3")
    with pytest.raises(ValueError):
        list(answerer.stream("질문"))
    assert requests == []


# --- 서버 ---


def read_sse(body):
    blocks = [block.split("\n") for block in body.strip().split("\n\n")]
    return [(name.removeprefix("event: "), json.loads(data.removeprefix("data: "))) for name, data in blocks]


@pytest.fixture
def post():
    def _post(body, answerer):
        app.dependency_overrides[get_answerer] = lambda: answerer
        return TestClient(app).post("/ask/stream", json=body)

    yield _post
    app.dependency_overrides.clear()


def test_endpoint_sends_events(post):
    response = post({"question": "언제까지 내요?"}, make_answerer(GOOD)[0])
    assert response.headers["content-type"].startswith("text/event-stream")
    events = read_sse(response.text)
    assert names(events) == ["status", "sources", "delta", "done"]
    assert text_of(events) == GOOD["message"]


def test_model_failure_becomes_error_event_without_detail(post):
    response = post({"question": "질문"}, make_answerer(500)[0])
    assert names(read_sse(response.text)) == ["status", "error"]
    assert "내부 정보" not in response.text


def test_empty_question_is_422(post):
    assert post({"question": " "}, make_answerer()[0]).status_code == 422
