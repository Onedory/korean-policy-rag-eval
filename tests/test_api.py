"""서버의 상태 코드와 응답 형식을 확인한다. 모델과 색인은 불러오지 않는다."""

import pytest
from fastapi.testclient import TestClient

from app.main import app, get_answerer
from app.schemas import AskResponse, Meta
from rag.generate import AnswerResult
from rag.llm import LLMError, LLMOutputError

RESPONSE = AskResponse(
    action="clarify",
    message="퇴사한 이유를 알려 주세요.",
    missing_info=["퇴사 사유"],
    citations=[],
    as_of="2026-11-30",
    disclaimer="안내",
    meta=Meta(model="m", prompt_version="v1", latency_ms=1),
)


class FakeAnswerer:
    def __init__(self, error=None):
        self.error = error
        self.questions = []

    def answer(self, question):
        self.questions.append(question)
        if self.error:
            raise self.error
        return AnswerResult(RESPONSE, [])


@pytest.fixture
def post():
    def _post(body, answerer):
        app.dependency_overrides[get_answerer] = lambda: answerer
        # with 문 없이 쓰면 서버 시작 단계(모델 불러오기)를 실행하지 않는다.
        return TestClient(app).post("/ask", json=body)

    yield _post
    app.dependency_overrides.clear()


def test_ask_returns_documented_format(post):
    answerer = FakeAnswerer()
    response = post({"question": "  그거 받을 수 있어요? "}, answerer)
    assert response.status_code == 200
    assert response.json() == RESPONSE.model_dump()
    assert answerer.questions == ["그거 받을 수 있어요?"]


@pytest.mark.parametrize("body", [{"question": ""}, {"question": " \n"}, {}])
def test_empty_question_is_422_without_calling_model(post, body):
    answerer = FakeAnswerer()
    assert post(body, answerer).status_code == 422
    assert answerer.questions == []


@pytest.mark.parametrize("error", [LLMError("HTTP 500: 내부 정보", 500), LLMOutputError("형식 오류")])
def test_model_failure_is_502_and_hides_detail(post, error):
    response = post({"question": "질문"}, FakeAnswerer(error))
    assert response.status_code == 502
    assert "내부 정보" not in response.text
    assert "action" not in response.json()
