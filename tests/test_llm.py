"""가짜 서버로 LLM 클라이언트를 확인한다. 실제 API는 호출하지 않는다."""

import json

import httpx
import pytest
from pydantic import BaseModel, ConfigDict

from app.config import ModelConfig
from rag.llm import LLMClient, LLMError, LLMOutputError

SECRET = "secret-key-123"


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    """다시 부르기 전에 기다리는 시간을 없앤다."""
    monkeypatch.setattr("time.sleep", lambda seconds: None)


MESSAGES = [{"role": "user", "content": "안녕"}]


class Reply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str


def completion(content, usage=True) -> httpx.Response:
    body = {"model": "served-model", "choices": [{"message": {"content": content}}]}
    if usage:
        body["usage"] = {"prompt_tokens": 10, "completion_tokens": 5}
    return httpx.Response(200, json=body)


def make_client(*replies):
    """replies를 순서대로 돌려주는 클라이언트와, 받은 요청 목록을 만든다."""
    requests, queue = [], list(replies)

    def handler(request):
        requests.append(request)
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    config = ModelConfig(base_url="https://test/v1", model="asked-model", api_key=SECRET)
    return LLMClient(config, httpx.MockTransport(handler)), requests


def test_structured_output_request_and_result():
    client, requests = make_client(completion('{"message": "반가워요"}'))
    result = client.ask(MESSAGES, Reply)

    assert result.parsed.message == "반가워요"
    assert result.model == "served-model"
    assert (result.input_tokens, result.output_tokens) == (10, 5)

    sent = json.loads(requests[0].content)
    assert str(requests[0].url) == "https://test/v1/chat/completions"
    assert set(sent) == {"model", "messages", "response_format"}  # temperature, seed 없음
    assert sent["response_format"]["json_schema"]["strict"] is True
    assert sent["response_format"]["json_schema"]["schema"]["additionalProperties"] is False


def test_prompt_mode_sends_schema_as_instruction():
    client, requests = make_client(completion('{"message": "a"}'))
    client.ask(MESSAGES, Reply, use_schema=False)
    sent = json.loads(requests[0].content)
    assert "response_format" not in sent
    assert "additionalProperties" in sent["messages"][0]["content"]
    assert sent["messages"][1:] == MESSAGES


@pytest.mark.parametrize("bad", ["JSON 아님", '{"other": 1}', None])
def test_retries_once_and_counts_tokens_of_both_calls(bad):
    client, requests = make_client(completion(bad), completion('{"message": "a"}'))
    result = client.ask(MESSAGES, Reply)
    assert len(requests) == 2
    assert (result.input_tokens, result.output_tokens) == (20, 10)


def test_stops_after_second_bad_output():
    client, requests = make_client(completion("x"), completion("x"), completion('{"message": "a"}'))
    with pytest.raises(LLMOutputError):
        client.ask(MESSAGES, Reply)
    assert len(requests) == 2


def test_missing_usage_is_none_not_zero():
    client, _ = make_client(completion('{"message": "a"}', usage=False))
    assert client.ask(MESSAGES, Reply).input_tokens is None


@pytest.mark.parametrize("status", [400, 401, 403, 500])
def test_http_error_keeps_status_and_hides_key(status):
    client, requests = make_client(httpx.Response(status, text=f"bad key {SECRET}"))
    with pytest.raises(LLMError) as error:
        client.ask(MESSAGES, Reply)
    assert error.value.status == status
    assert SECRET not in str(error.value)
    assert len(requests) == 1  # HTTP 오류는 다시 시도하지 않는다.


@pytest.mark.parametrize(
    "reply",
    [httpx.ConnectError(f"failed {SECRET}"), httpx.Response(200, text="<html>"), httpx.Response(200, json={})],
)
def test_broken_responses_become_llm_error(reply):
    client, _ = make_client(reply)
    with pytest.raises(LLMError) as error:
        client.ask(MESSAGES, Reply)
    assert SECRET not in str(error.value)


def test_list_models():
    client, requests = make_client(httpx.Response(200, json={"data": [{"id": "a"}, {"id": "b"}]}))
    assert client.list_models() == ["a", "b"]
    assert str(requests[0].url) == "https://test/v1/models"


def test_json_in_code_block_is_accepted_without_retry():
    client, requests = make_client(completion('```json\n{"message": "a"}\n```'))
    assert client.ask(MESSAGES, Reply, use_schema=False).parsed.message == "a"
    assert len(requests) == 1


def test_busy_server_is_retried():
    client, requests = make_client(httpx.Response(503), httpx.Response(503), completion('{"message": "a"}'))
    assert client.ask(MESSAGES, Reply).parsed.message == "a"
    assert len(requests) == 3


def test_busy_server_gives_up_after_waiting():
    client, requests = make_client(*[httpx.Response(503, text="busy")] * 3)
    with pytest.raises(LLMError) as error:
        client.ask(MESSAGES, Reply)
    assert error.value.status == 503 and len(requests) == 3


def stream(*chunks) -> httpx.Response:
    lines = [f"data: {json.dumps(chunk, ensure_ascii=False)}" for chunk in chunks] + ["data: [DONE]"]
    return httpx.Response(200, content="\n\n".join(lines).encode(), headers={"content-type": "text/event-stream"})


def test_cut_output_is_retried_with_stream():
    cut = {
        "model": "m",
        "choices": [{"message": {"content": '{"mess'}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    long_reply = stream(
        {"model": "m", "choices": [{"delta": {"role": "assistant", "content": ""}}]},
        {"model": "m", "choices": [{"delta": {"content": '{"message": "반가'}}]},
        {"model": "m", "choices": [{"delta": {"content": '워요"}'}, "finish_reason": "stop"}]},
        {"model": "m", "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 30}},
    )
    client, requests = make_client(httpx.Response(200, json=cut), long_reply)
    result = client.ask(MESSAGES, Reply)

    assert result.parsed.message == "반가워요"
    assert (result.model, result.input_tokens, result.output_tokens) == ("m", 20, 35)
    first, second = [json.loads(request.content) for request in requests]
    assert "stream" not in first and "max_tokens" not in first
    assert second["stream"] is True and second["max_tokens"] == 8000


def test_broken_stream_is_not_accepted():
    cut = {"model": "m", "choices": [{"message": {"content": "{"}, "finish_reason": "length"}]}
    half = stream({"model": "m", "choices": [{"delta": {"content": '{"message": "a'}}]})
    client, _ = make_client(httpx.Response(200, json=cut), half)
    with pytest.raises(LLMOutputError, match="length, None"):
        client.ask(MESSAGES, Reply)


def test_format_error_tells_why_output_ended():
    cut = {"model": "m", "choices": [{"message": {"content": "{"}, "finish_reason": "length"}]}
    client, _ = make_client(*[httpx.Response(200, json=cut)] * 2)
    with pytest.raises(LLMOutputError, match="length, length"):
        client.ask(MESSAGES, Reply)


def test_output_limit_name_follows_server():
    cut = {"model": "m", "choices": [{"message": {"content": "{"}, "finish_reason": "length"}]}
    refused = httpx.Response(400, text="Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead.")
    reply = stream({"model": "m", "choices": [{"delta": {"content": '{"message": "a"}'}, "finish_reason": "stop"}]})
    client, requests = make_client(httpx.Response(200, json=cut), refused, reply)
    assert client.ask(MESSAGES, Reply).parsed.message == "a"
    sent = json.loads(requests[2].content)
    assert sent["max_completion_tokens"] == 8000 and "max_tokens" not in sent
