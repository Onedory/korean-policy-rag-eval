"""가짜 모델로 답변 생성과 인용 검사를 확인한다. 실제 API는 호출하지 않는다."""

import json
import logging

import httpx
import pytest

from app.config import ModelConfig
from rag.chunk import Chunk
from rag.generate import FALLBACK_MESSAGE, Answerer
from rag.llm import LLMClient, LLMError
from rag.retrieve import Hit, SearchResult

CHUNKS = [
    Chunk("a#01", "a", "이주비", "이주비의 신청", "이주비 > 이주비의 신청\n- 14일 이내에\n제출해야 합니다.", "url-a", "2026-11-30"),
    Chunk("b#01", "b", "평균임금", "계산", "평균임금 > 계산\n- 총일수로 나눕니다.", "url-b", "2026-11-15"),
]


class FakeRetriever:
    def find(self, question):
        return SearchResult([Hit(chunk, 0.5) for chunk in CHUNKS], [{"model": "search"}])


def draft(action="answer", message="14일 안에 내세요.", missing=(), citations=(("a#01", "14일 이내에 제출해야 합니다."),)):
    return {
        "action": action,
        "message": message,
        "missing_info": list(missing),
        "citations": [{"chunk_id": chunk_id, "quote": quote} for chunk_id, quote in citations],
    }


def make_answerer(*drafts):
    """drafts를 순서대로 답하는 모델을 연결한다. 숫자는 HTTP 오류 상태다."""
    requests, queue = [], list(drafts)

    def handler(request):
        requests.append(json.loads(request.content))
        reply = queue.pop(0)
        if isinstance(reply, int):
            return httpx.Response(reply, text="error")
        content = json.dumps(reply, ensure_ascii=False)
        return httpx.Response(200, json={"model": "served", "choices": [{"message": {"content": content}}]})

    client = LLMClient(ModelConfig("https://test/v1", "asked", "key"), httpx.MockTransport(handler))
    return Answerer(FakeRetriever(), client, "v1"), requests


def test_answer_fills_source_from_chunk():
    answerer, requests = make_answerer(draft())
    result = answerer.answer("언제까지 내요?")
    response = result.response

    assert response.action == "answer"
    # 줄바꿈 차이는 무시하고 통과하며, 제목과 주소는 모델이 아니라 청크에서 온다.
    assert response.citations[0].model_dump() == {
        "chunk_id": "a#01",
        "title": "이주비",
        "section": "이주비의 신청",
        "url": "url-a",
        "quote": "14일 이내에 제출해야 합니다.",
    }
    assert response.as_of == "2026-11-30"
    assert (response.meta.model, response.meta.prompt_version) == ("served", "v1")
    assert (len(result.hits), len(result.llm_responses), result.rejections) == (2, 1, [])
    assert result.search_responses == [{"model": "search"}]

    system, user = requests[0]["messages"]
    assert "insufficient" in system["content"]
    assert 'id="a#01"' in user["content"] and "언제까지 내요?" in user["content"]


@pytest.mark.parametrize(
    "bad",
    [
        draft(citations=()),
        draft(citations=[("없는청크#01", "14일 이내에")]),
        draft(citations=[("a#01", "30일 이내에 제출해야 합니다.")]),
        draft(citations=[("b#01", "14일 이내에")]),  # 다른 청크에 있는 구절
        draft(citations=[("a#01", "이주비의 신청")]),  # 우리가 붙인 제목 경로
        draft(citations=[("a#01", " ")]),
        draft(citations=[("a#01", "14일 이내에"), ("a#01", "지어낸 구절")]),  # 하나만 가짜여도 거부
        draft(message=" "),
    ],
)
def test_fake_citation_is_never_returned(bad, caplog):
    answerer, requests = make_answerer(bad, bad)
    with caplog.at_level(logging.WARNING):
        result = answerer.answer("질문")
    assert len(requests) == 2  # 한 번만 다시 생성한다.
    assert result.response.action == "insufficient"
    assert result.response.message == FALLBACK_MESSAGE
    assert result.response.citations == []
    assert len(result.rejections) == len(caplog.records) == 2


def test_second_generation_can_recover():
    answerer, _ = make_answerer(draft(citations=()), draft())
    result = answerer.answer("질문")
    assert result.response.action == "answer"
    assert (len(result.rejections), len(result.llm_responses)) == (1, 2)


@pytest.mark.parametrize(("action", "missing"), [("clarify", ["퇴사 사유"]), ("insufficient", [])])
def test_other_actions_need_no_citation(action, missing):
    answerer, _ = make_answerer(draft(action, "안내", missing, citations=()))
    response = answerer.answer("질문").response
    assert (response.action, response.missing_info, response.citations) == (action, missing, [])
    assert response.as_of == "2026-11-15"  # 인용이 없으면 검색된 문서 중 가장 이른 기준일


def test_model_error_is_not_hidden():
    answerer, _ = make_answerer(500)
    with pytest.raises(LLMError):
        answerer.answer("질문")
