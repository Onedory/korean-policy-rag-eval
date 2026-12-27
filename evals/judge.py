"""LLM Judge가 수용기준, 근거 충실성, 질문 관련성을 판정한다."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from evals.dataset import Item
from rag.llm import LLMClient

PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"
CRITERION_PROMPT = PROMPT_DIR / "judge_criterion.md"
CLAIMS_PROMPT = PROMPT_DIR / "judge_claims.md"
RELEVANCE_PROMPT = PROMPT_DIR / "judge_relevance.md"

Verdict = Literal["예", "아니오"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# 항목의 순서가 곧 모델이 쓰는 순서다. 판정을 먼저 쓰면 이유를 끼워 맞추기 쉬워 마지막에 둔다.
class CriterionVerdict(StrictModel):
    quote: str
    reason: str
    verdict: Verdict


class RelevanceVerdict(CriterionVerdict):
    """형식은 같고 quote에는 질문과 관계없는 구절을 쓴다."""


class ClaimVerdict(StrictModel):
    claim: str
    evidence: str
    verdict: Verdict


class ClaimList(StrictModel):
    claims: list[ClaimVerdict]


class Judge:
    """프롬프트 버전이나 개선 전후는 알려 주지 않는다. 알면 판정이 기울 수 있다."""

    def __init__(self, client: LLMClient, use_schema: bool = False):
        """엘리스의 Claude Sonnet 5.6은 구조화 출력을 거부해(HTTP 400) 기본은 지시문으로 JSON을 받는다."""
        self._client = client
        self._use_schema = use_schema
        self._criterion_prompt = CRITERION_PROMPT.read_text(encoding="utf-8")
        self._claims_prompt = CLAIMS_PROMPT.read_text(encoding="utf-8")
        self._relevance_prompt = RELEVANCE_PROMPT.read_text(encoding="utf-8")

    def judge(self, item: Item, message: str, cited_texts: list[str] | None) -> dict:
        """cited_texts가 None이면 근거 충실성은 판정하지 않는다."""
        responses, criteria = [], []
        # 기준을 한꺼번에 물으면 앞의 판정이 뒤의 판정에 영향을 줄 수 있어 하나씩 묻는다.
        for criterion in item.criteria:
            parts = {"질문": item.question, "답변": message, "수용기준": criterion.text}
            result = self._ask(self._criterion_prompt, CriterionVerdict, parts)
            responses += result.responses
            criteria.append({"id": criterion.id, **result.parsed.model_dump()})

        claims = None
        if cited_texts is not None:
            parts = {"질문": item.question, "문서": "\n\n".join(cited_texts), "답변": message}
            result = self._ask(self._claims_prompt, ClaimList, parts)
            responses += result.responses
            claims = [claim.model_dump() for claim in result.parsed.claims]
        return {"criteria": criteria, "claims": claims, "llm_responses": responses}

    def judge_relevance(self, question: str, message: str) -> dict:
        """Ragas처럼 답변에서 질문을 거꾸로 만들지 않는다. 되묻거나 거부한 답이 정답이어도 낮게 나오기 때문이다."""
        result = self._ask(self._relevance_prompt, RelevanceVerdict, {"질문": question, "답변": message})
        return {**result.parsed.model_dump(), "llm_responses": result.responses}

    def _ask(self, prompt: str, schema: type[BaseModel], parts: dict[str, str]):
        content = "\n\n".join(f"<{name}>\n{text}\n</{name}>" for name, text in parts.items())
        messages = [{"role": "system", "content": prompt}, {"role": "user", "content": content}]
        return self._client.ask(messages, schema, self._use_schema)
