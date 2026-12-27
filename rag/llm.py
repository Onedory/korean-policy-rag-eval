"""엘리스 ML API(OpenAI 호환)를 호출하고, 응답을 Pydantic으로 검사한다."""

import json
import re
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Generic, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.config import ModelConfig

T = TypeVar("T", bound=BaseModel)

# 첫 시도와 재시도 한 번
MAX_ATTEMPTS = 2
# 서버가 잠시 바쁠 때 나는 오류. 잠깐 기다렸다가 다시 부르면 대부분 풀린다.
BUSY_STATUS = (429, 502, 503, 504)
WAIT_SECONDS = (2, 6)
# 출력이 길어 중간에 잘렸을 때 다시 부르는 설정.
# 엘리스는 한 번에 받는 응답을 2000토큰으로 제한해, 더 길게 받으려면 스트리밍으로 요청해야 한다.
STREAM = {"stream": True, "stream_options": {"include_usage": True}}
LONG_OUTPUT = {"max_tokens": 8000} | STREAM
# 추론 모델은 답하기 전에 오래 생각할 수 있어 넉넉하게 둔다.
TIMEOUT_SECONDS = 120


class LLMError(Exception):
    """호출 자체가 실패했다. HTTP 오류면 status에 상태 코드가 있다."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class LLMOutputError(LLMError):
    """호출은 됐지만 출력이 요구한 형식과 끝내 맞지 않았다."""


@dataclass(frozen=True)
class LLMResult(Generic[T]):
    parsed: T
    # 재시도에도 비용이 들기 때문에 버린 응답까지 모두 남긴다.
    responses: list[dict]

    @property
    def model(self) -> str | None:
        """요청한 이름이 아니라 응답에 적힌 모델 ID"""
        return self.responses[-1].get("model")

    @property
    def input_tokens(self) -> int | None:
        return self._sum_usage("prompt_tokens")

    @property
    def output_tokens(self) -> int | None:
        return self._sum_usage("completion_tokens")

    def _sum_usage(self, key: str) -> int | None:
        counts = [(response.get("usage") or {}).get(key) for response in self.responses]
        # 사용량이 없는 응답이 있으면 0으로 꾸미지 않고 모른다고 표시한다.
        return None if None in counts else sum(counts)


class LLMClient:
    def __init__(self, config: ModelConfig, transport: httpx.BaseTransport | None = None, options: dict | None = None):
        # transport는 테스트에서 가짜 서버를 넣을 때만 쓴다. options는 요청마다 함께 보낼 설정이다(예: 추론 강도).
        self.config = config
        self._options = options or {}
        self._http = httpx.Client(
            headers={"Authorization": f"Bearer {config.api_key}"},
            timeout=TIMEOUT_SECONDS,
            transport=transport,
        )

    def list_models(self) -> list[str]:
        """이 주소에서 쓸 수 있는 모델 ID를 돌려준다."""
        body = self._request("GET", "/models")
        try:
            return [item["id"] for item in body["data"]]
        except (KeyError, TypeError):
            raise LLMError("모델 목록의 형식이 예상과 다릅니다.") from None

    def ask(self, messages: list[dict], schema: type[T], use_schema: bool = True) -> LLMResult[T]:
        """schema 형식의 답을 받는다. 형식이 틀리면 한 번만 다시 요청한다.

        use_schema=False면 구조화 출력 대신 지시문으로 JSON을 요구한다.
        """
        payload = build_payload(self.config.model, messages, schema, use_schema) | self._options
        responses = []
        for _ in range(MAX_ATTEMPTS):
            body = self._complete(payload)
            responses.append(body)
            try:
                return LLMResult(schema.model_validate_json(remove_code_block(get_content(body))), responses)
            except ValidationError:
                if stop_reason(body) == "length":
                    payload = payload | LONG_OUTPUT
        reasons = ", ".join(str(stop_reason(body)) for body in responses)
        raise LLMOutputError(f"출력이 {MAX_ATTEMPTS}번 모두 {schema.__name__} 형식과 달랐습니다. 끝난 이유: {reasons}")

    def stream(self, messages: list[dict], schema: type[BaseModel]) -> Iterator[dict]:
        """모델이 쓰는 대로 조각을 하나씩 돌려준다. 형식 검사와 다시 요청하는 일은 받는 쪽에서 한다."""
        payload = build_payload(self.config.model, messages, schema, True) | self._options | STREAM
        url = self.config.base_url + "/chat/completions"
        try:
            for seconds in (*WAIT_SECONDS, None):
                with self._http.stream("POST", url, json=payload) as response:
                    if response.status_code in BUSY_STATUS and seconds is not None:
                        time.sleep(seconds)
                        continue
                    if response.is_error:
                        response.read()
                        raise LLMError(self._describe_error(response), response.status_code)
                    yield from read_events(response.iter_lines())
                    return
        except httpx.HTTPError as error:
            raise LLMError(f"연결 실패: {type(error).__name__}") from None

    def _complete(self, payload: dict) -> dict:
        try:
            return self._request("POST", "/chat/completions", payload)
        except LLMError as error:
            # 출력 길이를 정하는 이름이 모델마다 다르다. 모델 이름으로 가르지 않고, 서버가 알려 준 이름으로 바꾼다.
            if error.status != 400 or "max_tokens" not in payload or "max_completion_tokens" not in str(error):
                raise
        renamed = {key: value for key, value in payload.items() if key != "max_tokens"}
        return self._request("POST", "/chat/completions", renamed | {"max_completion_tokens": payload["max_tokens"]})

    def _send(self, method: str, path: str, payload: dict | None) -> httpx.Response:
        try:
            return self._http.request(method, self.config.base_url + path, json=payload)
        except httpx.HTTPError as error:
            # 원래 예외의 문구에는 요청 정보가 섞일 수 있어 종류만 남긴다.
            raise LLMError(f"연결 실패: {type(error).__name__}") from None

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        response = self._send(method, path, payload)
        for seconds in WAIT_SECONDS:
            if response.status_code not in BUSY_STATUS:
                break
            time.sleep(seconds)
            response = self._send(method, path, payload)

        if response.is_error:
            raise LLMError(self._describe_error(response), response.status_code)
        try:
            body = response.json()
        except ValueError:
            body = join_stream(response.text)
        if not isinstance(body, dict):
            raise LLMError("응답이 JSON 객체가 아닙니다. BASE_URL을 확인하세요.")
        return body

    def _describe_error(self, response: httpx.Response) -> str:
        # 인증 오류의 본문에는 Key 일부가 들어 있을 수 있어 출력하지 않는다.
        if response.status_code in (401, 403):
            return f"HTTP {response.status_code}: Key 또는 접근 권한을 확인하세요."
        body = response.text.replace(self.config.api_key, "[KEY]")
        return f"HTTP {response.status_code}: {body[:300]}"


def build_payload(model: str, messages: list[dict], schema: type[BaseModel], use_schema: bool) -> dict:
    """temperature와 seed는 지원을 확인하지 못해 보내지 않는다."""
    json_schema = schema.model_json_schema()
    if use_schema:
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "strict": True, "schema": json_schema},
        }
        return {"model": model, "messages": messages, "response_format": response_format}

    instruction = "다음 JSON Schema에 맞는 JSON만 출력하세요. 설명과 코드 블록은 쓰지 마세요.\n"
    instruction += json.dumps(json_schema, ensure_ascii=False)
    return {"model": model, "messages": [{"role": "system", "content": instruction}, *messages]}


def read_events(lines: Iterable[str]) -> Iterator[dict]:
    """스트리밍 응답의 'data: {...}' 줄을 하나씩 읽는다."""
    for line in lines:
        data = line.removeprefix("data:").strip()
        if not line.startswith("data:") or data == "[DONE]":
            continue
        try:
            chunk = json.loads(data)
        except ValueError:
            raise LLMError("스트리밍 조각을 읽을 수 없습니다.") from None
        if "error" in chunk:
            raise LLMError("모델이 쓰는 도중에 오류를 보냈습니다.")
        yield chunk


def piece_text(chunk: dict) -> str:
    """조각 하나에 든 글. 사용량만 든 마지막 조각은 빈 문자열이다."""
    return "".join((choice.get("delta") or {}).get("content") or "" for choice in chunk.get("choices") or [])


def join_stream(text: str) -> dict | None:
    """스트리밍으로 나뉘어 온 조각을 한 번에 받은 응답과 같은 모양으로 합친다."""
    content, reason, model, usage = "", None, None, None
    try:
        chunks = list(read_events(text.splitlines()))
    except LLMError:
        return None
    for chunk in chunks:
        model = chunk.get("model") or model
        # 사용량은 choices가 빈 마지막 조각에 들어 있다.
        usage = chunk.get("usage") or usage
        content += piece_text(chunk)
        for choice in chunk.get("choices") or []:
            reason = choice.get("finish_reason") or reason
    if not chunks:
        return None
    return {"model": model, "choices": [{"message": {"content": content}, "finish_reason": reason}], "usage": usage}


def get_content(body: dict) -> str:
    try:
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise LLMError("응답에 choices[0].message.content가 없습니다.") from None
    # 모델이 답을 거부하면 null이 올 수 있다. 빈 문자열은 형식 오류로 처리된다.
    return content or ""


def stop_reason(body: dict) -> str | None:
    """모델이 출력을 끝낸 이유. 길이 제한에 걸려 잘리면 length다."""
    return body["choices"][0].get("finish_reason")


def remove_code_block(text: str) -> str:
    """지시문으로 JSON을 요구하면 ```json 안에 넣어 주는 모델이 있다. 내용은 맞으므로 재시도하지 않고 벗긴다."""
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
