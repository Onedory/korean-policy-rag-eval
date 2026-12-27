"""정답 근거가 검색 순위 몇 위에 있는지 본다. API는 쓰지 않고 Dev 문항만 본다.

python -m evals.search_depth

바로 아래 순위에 있으면 더 많이 가져오면 되고, 아주 멀리 있으면 질문이나 검색 방식을 바꿔야 한다.
"""

import sys

from app.config import ConfigError, load_embedding_config, load_env_file
from evals.dataset import GOLD_PATH, Item, load_items
from evals.metrics import average, has_evidence, recall
from rag.chunk import Chunk
from rag.retrieve import Retriever

DEPTHS = (5, 10, 20, 50)
ALL = 1000  # 청크 수보다 크게 잡아 전체 순위를 받는다.


def evidence_ranks(item: Item, chunks: list[Chunk]) -> list[int | None]:
    return [
        next((rank for rank, chunk in enumerate(chunks, 1) if has_evidence(chunk, evidence)), None)
        for evidence in item.evidence
    ]


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    load_env_file()
    try:
        model = load_embedding_config().model
        retriever = Retriever.load(model)
    except (ConfigError, FileNotFoundError, ValueError) as error:
        print("오류:", error)
        return 1
    items = [item for item in load_items(GOLD_PATH) if item.split == "dev" and item.evidence]
    ranked = {item.id: [hit.chunk for hit in retriever.search(item.question, ALL)] for item in items}

    print(f"{model}, 근거가 있는 Dev {len(items)}문항")
    for depth in DEPTHS:
        print(f"  Recall@{depth}: {average([recall(item, ranked[item.id][:depth]) for item in items]):.3f}")
    print("\n근거 순위 (5위 안에 모두 들지 못한 문항)")
    for item in items:
        ranks = evidence_ranks(item, ranked[item.id])
        if any(rank is None or rank > 5 for rank in ranks):
            print(f"  {item.id} {ranks}  {item.question[:40]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
