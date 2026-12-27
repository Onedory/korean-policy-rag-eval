"""가짜 Judge로 요청과 판정 형식을 확인한다. 실제 API는 호출하지 않는다."""

import json

import httpx

from app.config import ModelConfig
from evals.dataset import Item
from evals.judge import Judge
from rag.llm import LLMClient

ITEM = Item(
    id="G001",
    split="dev",
    type="fact",
    question="언제까지 내요?",
    expected_action="answer",
    evidence=[{"doc_id": "d", "quote": "14일"}],
    criteria=[{"id": "G001-C1", "text": "14일이라고 말한다"}, {"id": "G001-C2", "text": "고용센터를 안내한다"}],
    origin="manual",
    author="본인",
    reviewed=True,
)


def make_judge(*replies):
    requests, queue = [], list(replies)

    def handler(request):
        requests.append(json.loads(request.content))
        content = json.dumps(queue.pop(0), ensure_ascii=False)
        return httpx.Response(200, json={"model": "judge", "choices": [{"message": {"content": content}}]})

    client = LLMClient(ModelConfig("https://test/v1", "asked", "key"), httpx.MockTransport(handler))
    return Judge(client), requests


YES = {"quote": "14일 안에", "reason": "기한을 말함", "verdict": "예"}
NO = {"quote": "", "reason": "안내가 없음", "verdict": "아니오"}
CLAIMS = {"claims": [{"claim": "14일 안에 낸다", "evidence": "14일 이내", "verdict": "예"}]}


def test_each_criterion_is_asked_separately():
    judge, requests = make_judge(YES, NO, CLAIMS)
    result = judge.judge(ITEM, "14일 안에 내세요.", ["이주비\n14일 이내"])

    assert [(c["id"], c["verdict"]) for c in result["criteria"]] == [("G001-C1", "예"), ("G001-C2", "아니오")]
    assert [claim["verdict"] for claim in result["claims"]] == ["예"]
    assert len(result["llm_responses"]) == len(requests) == 3

    first, second, claims = [request["messages"][-1]["content"] for request in requests]
    assert "14일이라고 말한다" in first and "고용센터를 안내한다" not in first
    assert "고용센터를 안내한다" in second
    assert "14일 이내" in claims
    assert all("response_format" not in request for request in requests)


def test_judge_is_not_told_the_prompt_version():
    judge, requests = make_judge(YES, YES)
    judge.judge(ITEM, "14일 안에 내세요.", None)
    sent = json.dumps(requests, ensure_ascii=False)
    assert "v1" not in sent.replace("https://test/v1", "") and "개선" not in sent


def test_no_claims_are_asked_without_documents():
    judge, requests = make_judge(YES, YES)
    assert judge.judge(ITEM, "언제 퇴사했나요?", None)["claims"] is None
    assert len(requests) == 2


def test_relevance_sees_only_question_and_answer():
    judge, requests = make_judge(YES)
    result = judge.judge_relevance("언제까지 내요?", "14일 안에 내세요.")
    assert result["verdict"] == "예" and len(result["llm_responses"]) == 1
    content = requests[0]["messages"][-1]["content"]
    assert "언제까지 내요?" in content and "14일 안에 내세요." in content and "수용기준" not in content
