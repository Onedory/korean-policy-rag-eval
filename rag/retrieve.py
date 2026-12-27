"""질문과 가장 비슷한 청크를 찾는다.

python -m rag.retrieve "질문"              EMBEDDING_MODEL로 검색
python -m rag.retrieve "질문" --compare    COMPARE_EMBEDDING_MODEL로 검색
"""

import argparse
import sys
import time
from dataclasses import dataclass, field

from app.config import ConfigError, load_embedding_config, load_env_file
from rag.chunk import Chunk
from rag.index import Embedder, Index, index_path, load_index

TOP_K = 5


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class SearchResult:
    hits: list[Hit]
    # 검색에 LLM을 썼으면 비용을 계산할 수 있게 원본 응답을 남긴다.
    llm_responses: list[dict] = field(default_factory=list)


class Retriever:
    def __init__(self, index: Index, embedder: Embedder):
        self._index = index
        self._embedder = embedder

    @classmethod
    def load(cls, model: str) -> "Retriever":
        index = load_index(index_path(model))
        # 색인을 만들 때와 같은 버전의 모델로 질문을 임베딩해야 점수가 의미 있다.
        return cls(index, Embedder(model, index.meta["revision"]))

    @property
    def meta(self) -> dict:
        """색인을 만든 모델의 이름, 리비전, 프롬프트."""
        return self._index.meta

    @property
    def chunks(self) -> list[Chunk]:
        return self._index.chunks

    def find(self, question: str) -> SearchResult:
        return SearchResult(self.search(question))

    def search(self, question: str, k: int = TOP_K) -> list[Hit]:
        chunks = self._index.chunks
        scores, rows = self._index.vectors.search(self._embedder.embed_query(question), len(chunks))
        # 점수가 같으면 문서 순서로 정렬해 순위가 항상 같게 한다.
        ranked = sorted(zip(scores[0].tolist(), rows[0].tolist()), key=lambda pair: (-pair[0], pair[1]))
        return [Hit(chunks[row], score) for score, row in ranked[:k]]


def show(hits: list[Hit]) -> None:
    for rank, hit in enumerate(hits, 1):
        header, body = hit.chunk.text.split("\n", 1)
        print(f"\n{rank}. {hit.score:.4f}  {hit.chunk.chunk_id}  {header}")
        print("  ", body.replace("\n", " ")[:120])


def main() -> int:
    parser = argparse.ArgumentParser(description="상위 5개 청크 검색")
    parser.add_argument("question")
    parser.add_argument("--compare", action="store_true", help="비교 후보 임베딩 모델을 쓴다")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")

    load_env_file()
    try:
        config = load_embedding_config()
        model = config.compare_model if args.compare else config.model
        if model is None:
            raise ConfigError("COMPARE_EMBEDDING_MODEL이 비어 있습니다.")
        retriever = Retriever.load(model)
    except (ConfigError, FileNotFoundError) as error:
        print("오류:", error)
        return 1

    start = time.perf_counter()
    hits = retriever.search(args.question)
    seconds = time.perf_counter() - start
    show(hits)

    same = hits == retriever.search(args.question)
    print(f"\n모델: {model}\n질의 시간: {seconds:.2f}초\n다시 검색한 결과: {'같음' if same else '다름'}")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
