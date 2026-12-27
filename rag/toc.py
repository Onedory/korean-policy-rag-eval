"""LLM이 안내서 목차를 보고 필요한 절을 고르게 해서 검색한다.

사용자는 "정년퇴직"이라고 묻지만 원문은 "정년의 도래로 이직"이라고 쓴다. 임베딩 검색은 이런 차이에 약해
근거가 50위 밖으로 밀리기도 한다. 목차는 짧아서 LLM이 한 번에 읽고 알맞은 곳을 고를 수 있다.
"""

from pydantic import BaseModel, ConfigDict

from rag.chunk import Chunk
from rag.llm import LLMClient
from rag.retrieve import Hit, Retriever, SearchResult

TOC_TOP_K = 10


class Sections(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sections: list[int]


def section_name(chunk: Chunk) -> str:
    return f"{chunk.title} > {chunk.section_path}"


def table_of_contents(chunks: list[Chunk]) -> list[str]:
    """'문서 제목 > 절 제목'을 원문 순서대로 한 번씩 담은 목차"""
    return list(dict.fromkeys(section_name(chunk) for chunk in chunks))


def build_message(toc: list[str], question: str) -> str:
    lines = "\n".join(f"{number}. {name}" for number, name in enumerate(toc, 1))
    return f"<toc>\n{lines}\n</toc>\n\n<question>\n{question}\n</question>"


def put_first(hits: list[Hit], toc: list[str], numbers: list[int]) -> list[Hit]:
    """고른 절의 청크를 고른 순서대로 앞에 둔다. 절 안의 순서와 나머지 청크는 임베딩 순위를 따른다."""
    # 모델이 목차에 없는 번호를 낼 수 있어 걸러낸다.
    names = [toc[number - 1] for number in dict.fromkeys(numbers) if 1 <= number <= len(toc)]
    chosen = [hit for name in names for hit in hits if section_name(hit.chunk) == name]
    return chosen + [hit for hit in hits if section_name(hit.chunk) not in names]


class TocRetriever:
    def __init__(self, retriever: Retriever, client: LLMClient, prompt: str):
        self._retriever = retriever
        self._client = client
        self._prompt = prompt
        self._toc = table_of_contents(retriever.chunks)

    @property
    def meta(self) -> dict:
        return self._retriever.meta

    def find(self, question: str) -> SearchResult:
        messages = [
            {"role": "system", "content": self._prompt},
            {"role": "user", "content": build_message(self._toc, question)},
        ]
        result = self._client.ask(messages, Sections)
        ranked = self._retriever.search(question, len(self._retriever.chunks))
        hits = put_first(ranked, self._toc, result.parsed.sections)
        return SearchResult(hits[:TOC_TOP_K], result.responses)
