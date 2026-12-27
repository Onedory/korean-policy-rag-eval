"""검색한 청크로 답을 만들고, 인용이 진짜인지 코드로 확인한다."""

import logging
import re
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError
from pydantic_core import from_json

from app.schemas import Action, AskResponse, Citation, Meta
from rag.llm import LLMClient, LLMOutputError, piece_text
from rag.retrieve import TOP_K, Hit, Retriever
from rag.toc import TOC_TOP_K, TocRetriever

logger = logging.getLogger(__name__)

PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"
# 첫 생성과 다시 생성 한 번
MAX_GENERATIONS = 2
DISCLAIMER = "제도 안내이며 수급 여부를 판정하지 않습니다."
FALLBACK_MESSAGE = "문서에서 확인된 근거로 답을 만들지 못했어요. 정확한 내용은 관할 고용센터에 문의해 주세요."


class DraftCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    quote: str


class Draft(BaseModel):
    """모델이 채우는 부분. 제목, 주소, 기준일은 지어내지 못하도록 코드가 채운다."""

    model_config = ConfigDict(extra="forbid")

    action: Action
    message: str
    missing_info: list[str]
    citations: list[DraftCitation]


class EvidenceFirstDraft(BaseModel):
    """내용은 같고 쓰는 순서만 다르다. 근거를 먼저 고르게 하고, 글을 내보내기 전에 인용을 검사할 수 있다."""

    model_config = ConfigDict(extra="forbid")

    action: Action
    missing_info: list[str]
    citations: list[DraftCitation]
    message: str


# 프롬프트에 적힌 출력 순서와 맞춘다. 여기에 없는 버전은 글을 먼저 쓴다.
DRAFT_FORMATS = {"v5": EvidenceFirstDraft, "v6": EvidenceFirstDraft}


@dataclass(frozen=True)
class AnswerResult:
    """API 응답과, 평가에서 원인을 찾을 때 쓸 중간 기록"""

    response: AskResponse
    hits: list[Hit]
    llm_responses: list[dict] = field(default_factory=list)
    search_responses: list[dict] = field(default_factory=list)
    # 인용 검사에 걸린 이유. 2개면 insufficient로 대체된 것이다.
    rejections: list[str] = field(default_factory=list)


def make_retriever(version: str, retriever: Retriever, client: LLMClient) -> Retriever | TocRetriever:
    """v1은 임베딩 검색 상위 5개, v2는 목차에서 고른 절을 앞에 둔 상위 10개다."""
    if version == "v1":
        return retriever
    if version == "v2":
        return TocRetriever(retriever, client, (PROMPT_DIR / "search_toc.md").read_text(encoding="utf-8"))
    raise ValueError(f"없는 검색 버전입니다: {version}")


SEARCH_TOP_K = {"v1": TOP_K, "v2": TOC_TOP_K}
Event = tuple[str, dict]  # 스트리밍으로 보낼 (이벤트 이름, 내용)


class Answerer:
    def __init__(self, retriever: Retriever | TocRetriever, client: LLMClient, prompt_version: str):
        self._retriever = retriever
        self._client = client
        self._prompt_version = prompt_version
        self._draft_format = DRAFT_FORMATS.get(prompt_version, Draft)
        self._system_prompt = (PROMPT_DIR / f"answer_{prompt_version}.md").read_text(encoding="utf-8")

    def answer(self, question: str) -> AnswerResult:
        """모델 호출 오류(LLMError)는 여기서 숨기지 않고 그대로 올려 보낸다."""
        start = time.perf_counter()
        found = self._retriever.find(question)
        hits = found.hits
        messages = build_messages(self._system_prompt, question, hits)

        llm_responses, rejections = [], []
        draft, model = None, None
        while draft is None and len(rejections) < MAX_GENERATIONS:
            result = self._client.ask(messages, self._draft_format)
            llm_responses += result.responses
            model = result.model
            problem = find_problem(result.parsed, hits)
            if problem is None:
                draft = result.parsed
            else:
                rejections.append(problem)
                logger.warning("답변 검사 실패 %d/%d: %s", len(rejections), MAX_GENERATIONS, problem)

        if draft is None:
            draft = Draft(action="insufficient", message=FALLBACK_MESSAGE, missing_info=[], citations=[])
        latency_ms = round((time.perf_counter() - start) * 1000)
        meta = Meta(model=model, prompt_version=self._prompt_version, latency_ms=latency_ms)
        return AnswerResult(build_response(draft, hits, meta), hits, llm_responses, found.llm_responses, rejections)


    def stream(self, question: str) -> Iterator[Event]:
        """answer와 같은 답을 쓰는 대로 나누어 보낸다. 인용 검사를 통과하기 전에는 글을 한 글자도 보내지 않는다."""
        if self._draft_format is not EvidenceFirstDraft:
            raise ValueError("글을 인용보다 먼저 쓰는 프롬프트는 스트리밍할 수 없습니다.")
        start = time.perf_counter()
        yield "status", {"step": "searching"}
        hits = self._retriever.find(question).hits
        yield "status", {"step": "writing"}
        messages = build_messages(self._system_prompt, question, hits)

        draft, model = None, None
        for number in range(1, MAX_GENERATIONS + 1):
            try:
                draft, model = yield from stream_draft(self._client.stream(messages, EvidenceFirstDraft), hits)
                break
            except RejectedDraft as problem:
                logger.warning("답변 검사 실패 %d/%d: %s", number, MAX_GENERATIONS, problem)
        if draft is None:
            draft = EvidenceFirstDraft(action="insufficient", missing_info=[], citations=[], message=FALLBACK_MESSAGE)
            yield from send_all(draft, hits)
        latency_ms = round((time.perf_counter() - start) * 1000)
        meta = Meta(model=model, prompt_version=self._prompt_version, latency_ms=latency_ms)
        yield "done", build_response(draft, hits, meta).model_dump()


# --- 스트리밍 ---

class RejectedDraft(Exception):
    """글을 내보내기 전에 검사에 걸렸다. 아직 보낸 것이 없으므로 다시 만들 수 있다."""


def stream_draft(chunks: Iterable[dict], hits: list[Hit]) -> Iterator[Event]:
    """조각을 이어 붙이며 읽다가, 인용이 모두 오면 검사하고 그때부터 글을 보낸다. 끝나면 (답, 모델 ID)를 돌려준다."""
    text, sent, model = "", 0, None
    for chunk in chunks:
        model = chunk.get("model") or model
        text += piece_text(chunk)
        partial = read_partial(text)
        if partial is None:
            continue
        if sent == 0:
            if problem := find_problem(partial, hits):
                raise RejectedDraft(problem)
            yield "sources", source_event(partial, hits)
        if len(partial.message) > sent:
            yield "delta", {"text": partial.message[sent:]}
            sent = len(partial.message)

    try:
        draft = EvidenceFirstDraft.model_validate_json(text)
    except ValidationError:
        if sent:
            raise LLMOutputError("글을 보내는 도중에 출력이 끊겼습니다.") from None
        raise RejectedDraft("출력 형식이 다름") from None
    if sent == 0:
        if problem := find_problem(draft, hits):
            raise RejectedDraft(problem)
        yield from send_all(draft, hits)
    return draft, model


def read_partial(text: str) -> EvidenceFirstDraft | None:
    """덜 온 JSON을 읽는다. 글이 시작됐으면 그 앞의 인용은 다 온 것이다. 아직이면 None이다."""
    if not text.strip():
        return None
    try:
        values = from_json(text, allow_partial="trailing-strings")
    except ValueError:
        return None
    # 모델이 순서를 어겨 글을 먼저 쓰면 마지막 항목이 글이 아니다. 그때는 끝까지 받은 뒤에 검사한다.
    if not isinstance(values, dict) or list(values) != list(EvidenceFirstDraft.model_fields):
        return None
    if not values["message"].strip():
        return None
    try:
        return EvidenceFirstDraft.model_validate(values)
    except ValidationError:
        return None


def source_event(draft: EvidenceFirstDraft, hits: list[Hit]) -> dict:
    """글보다 먼저 보여 줄 것: 행동, 되묻는 정보, 확인한 출처, 기준일"""
    response = build_response(draft, hits, Meta(model=None, prompt_version="", latency_ms=0))
    return response.model_dump(include={"action", "missing_info", "citations", "as_of", "disclaimer"})


def send_all(draft: EvidenceFirstDraft, hits: list[Hit]) -> Iterator[Event]:
    yield "sources", source_event(draft, hits)
    yield "delta", {"text": draft.message}


def build_messages(system_prompt: str, question: str, hits: list[Hit]) -> list[dict]:
    documents = "\n".join(
        f'<document id="{hit.chunk.chunk_id}" as_of="{hit.chunk.as_of}">\n{hit.chunk.text}\n</document>'
        for hit in hits
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"<documents>\n{documents}\n</documents>\n\n<question>\n{question}\n</question>"},
    ]


def find_problem(draft: Draft | EvidenceFirstDraft, hits: list[Hit]) -> str | None:
    """내보내면 안 되는 답이면 이유를 돌려준다."""
    if not draft.message.strip():
        return "답변 글이 비어 있음"
    if draft.action == "answer" and not draft.citations:
        return "answer인데 인용이 없음"

    chunks = {hit.chunk.chunk_id: hit.chunk for hit in hits}
    for citation in draft.citations:
        chunk = chunks.get(citation.chunk_id)
        if chunk is None:
            return f"검색 결과에 없는 청크를 인용함: {citation.chunk_id}"
        # 첫 줄은 우리가 붙인 제목 경로라서 근거가 될 수 없다.
        body = chunk.text.split("\n", 1)[1]
        quote = remove_spaces(citation.quote)
        if not quote or quote not in remove_spaces(body):
            return f"청크에 없는 구절을 인용함: {citation.chunk_id}"
    return None


def remove_spaces(text: str) -> str:
    return re.sub(r"\s+", "", text)


def build_response(draft: Draft | EvidenceFirstDraft, hits: list[Hit], meta: Meta) -> AskResponse:
    chunks = {hit.chunk.chunk_id: hit.chunk for hit in hits}
    citations = [
        Citation(
            chunk_id=item.chunk_id,
            title=chunks[item.chunk_id].title,
            section=chunks[item.chunk_id].section_path,
            url=chunks[item.chunk_id].page_url,
            quote=item.quote,
        )
        for item in draft.citations
    ]
    # 기준일이 다른 문서가 섞이면 가장 이른 날을 보여준다. 인용이 없으면 검색된 문서를 기준으로 한다.
    used = [chunks[item.chunk_id] for item in draft.citations] or list(chunks.values())
    return AskResponse(
        action=draft.action,
        message=draft.message,
        missing_info=draft.missing_info,
        citations=citations,
        as_of=min(chunk.as_of for chunk in used),
        disclaimer=DISCLAIMER,
        meta=meta,
    )
