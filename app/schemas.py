"""POST /ask의 요청과 응답 형식"""

from typing import Annotated, Literal

from pydantic import BaseModel, StringConstraints

Action = Literal["answer", "clarify", "insufficient"]


class AskRequest(BaseModel):
    # 공백만 있는 질문도 빈 질문으로 보고 422로 거부한다.
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Citation(BaseModel):
    chunk_id: str
    title: str
    section: str
    url: str
    quote: str


class Meta(BaseModel):
    model: str | None
    prompt_version: str
    latency_ms: int


class AskResponse(BaseModel):
    action: Action
    message: str
    missing_info: list[str]
    citations: list[Citation]
    as_of: str
    disclaimer: str
    meta: Meta
