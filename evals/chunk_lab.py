"""청크를 나누는 방법을 비교한다. 임베딩만 쓰므로 유료 호출이 없다. 색인을 새로 만들어 몇 분 걸린다.

python -m evals.chunk_lab

청크가 크면 한 번에 더 많은 글을 주게 되어 유리하다. 그래서 개수가 아니라 답변 모델에 주는 글자 수를 같게 맞춘다.
"""

import sys
from dataclasses import replace

from app.config import ConfigError, load_embedding_config, load_env_file
from evals.dataset import GOLD_PATH, Item, load_items
from evals.metrics import average, has_evidence, recall
from evals.report import REPORT_DIR
from rag.chunk import MAX_CHARS, Chunk, chunk_all
from rag.collect import load_sources
from rag.index import Embedder, build_index
from rag.retrieve import Retriever

# 답변 모델에 주는 글의 양. 지금 크기의 청크 5개와 10개에 해당한다.
BUDGETS = (MAX_CHARS * 5, MAX_CHARS * 10)
HUGE = 1_000_000


def cut_blindly(rows: list[dict], size: int = MAX_CHARS) -> list[Chunk]:
    """비교 대상. 소제목과 표를 무시하고 문서를 글자 수로만 자르며, 제목 경로도 붙이지 않는다."""
    documents: dict[str, list[Chunk]] = {}
    for chunk in chunk_all(rows, max_chars=HUGE):
        documents.setdefault(chunk.doc_id, []).append(chunk)
    pieces = []
    for doc_id, sections in documents.items():
        text = "\n".join(section.text.split("\n", 1)[1] for section in sections)
        for number, start in enumerate(range(0, len(text), size), 1):
            pieces.append(replace(sections[0], chunk_id=f"{doc_id}#{number:02d}", text=text[start : start + size]))
    return pieces


def take(chunks: list[Chunk], budget: int) -> list[Chunk]:
    """순위대로 담다가 글자 수를 넘기 직전에 멈춘다. 첫 청크는 길어도 담는다."""
    taken, used = [], 0
    for chunk in chunks:
        used += len(chunk.text)
        if taken and used > budget:
            break
        taken.append(chunk)
    return taken


def score(chunks: list[Chunk], items: list[Item], embedder: Embedder) -> dict:
    retriever = Retriever(build_index(chunks, embedder), embedder)
    ranked = {item.id: [hit.chunk for hit in retriever.search(item.question, len(chunks))] for item in items}
    evidence = [entry for item in items for entry in item.evidence]
    return {
        "count": len(chunks),
        "length": average([len(chunk.text) for chunk in chunks]),
        "whole": average([float(any(has_evidence(chunk, entry) for chunk in chunks)) for entry in evidence]),
        "recall": [average([recall(item, take(ranked[item.id], budget)) for item in items]) for budget in BUDGETS],
    }


def write_table(results: dict[str, dict], count: int) -> str:
    budgets = " | ".join(f"근거 Recall ({budget:,}자)" for budget in BUDGETS)
    lines = [
        "# 청크를 나누는 방법 비교",
        "",
        f"근거가 있는 {count}문항(Dev와, 결론을 이미 낸 Test)으로 임베딩 검색만 비교했다. 답변 모델에 주는 글자 수를 같게 맞췄다.",
        "",
        f"| 방법 | 청크 수 | 평균 길이 | 잘리지 않은 근거 | {budgets} |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, result in results.items():
        recalls = " | ".join(f"{value:.3f}" for value in result["recall"])
        lines.append(f"| {name} | {result['count']} | {result['length']:.0f}자 | {result['whole']:.3f} | {recalls} |")
    return "\n".join([
        *lines,
        "",
        "근거 인용문은 900자 청크 안에 들어가는 것만 골라 만들었으므로, '잘리지 않은 근거'는 900자에 유리한 값이다.",
        "",
    ])


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    load_env_file()
    try:
        embedder = Embedder(load_embedding_config().model)
        items = [item for item in load_items(GOLD_PATH) if item.evidence]
    except (ConfigError, ValueError) as error:
        print("오류:", error)
        return 1
    rows = load_sources()
    methods = {
        f"소제목, 최대 {MAX_CHARS}자 (지금)": chunk_all(rows),
        "소제목, 최대 450자": chunk_all(rows, max_chars=450),
        "소제목, 최대 1,800자": chunk_all(rows, max_chars=1800),
        f"{MAX_CHARS}자마다 자르기": cut_blindly(rows),
    }
    report = write_table({name: score(chunks, items, embedder) for name, chunks in methods.items()}, len(items))
    (REPORT_DIR / "chunk_comparison.md").write_text(report, encoding="utf-8", newline="\n")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
