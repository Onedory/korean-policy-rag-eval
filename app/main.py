"""실업급여 질의응답 API

uvicorn app.main:app --reload
"""

import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request

from app.config import load_embedding_config, load_env_file, load_model_config
from app.schemas import AskRequest, AskResponse
from rag.generate import Answerer, make_retriever
from rag.llm import LLMClient, LLMError
from rag.retrieve import Retriever

logger = logging.getLogger(__name__)

# Dev 비교(reports/experiments.md)에서 고른 버전
PROMPT_VERSION = "v3"
SEARCH_VERSION = "v2"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 임베딩 모델은 불러오는 데 오래 걸려 서버를 켤 때 한 번만 준비한다.
    load_env_file()
    retriever = Retriever.load(load_embedding_config().model)
    client = LLMClient(load_model_config("ANSWER"))
    app.state.answerer = Answerer(make_retriever(SEARCH_VERSION, retriever, client), client, PROMPT_VERSION)
    yield


app = FastAPI(title="실업급여 상담 RAG", lifespan=lifespan)


def get_answerer(request: Request) -> Answerer:
    return request.app.state.answerer


@app.post("/ask")
def ask(body: AskRequest, answerer: Annotated[Answerer, Depends(get_answerer)]) -> AskResponse:
    try:
        return answerer.answer(body.question).response
    except LLMError as error:
        # 시스템 오류를 '문서에 답이 없음'으로 보여주면 사용자가 잘못 이해하므로 구분한다.
        logger.error("답변 모델 호출 실패: %s", error)
        raise HTTPException(502, "답변 모델 호출에 실패했습니다. 잠시 후 다시 시도해 주세요.") from None
