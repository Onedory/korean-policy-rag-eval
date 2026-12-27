"""LLM을 쓰는 검색 방법 후보를 Dev 문항으로 시험한다. Test 문항은 쓰지 않는다.

python -m evals.search_lab              방법마다 Dev 20문항을 물어 LLM의 출력을 저장한다 (유료, 최대 80회)
python -m evals.search_lab --compare    저장한 출력으로 방법을 비교하고 reports/에 표를 만든다 (무료)
"""

import argparse
import sys

from pydantic import BaseModel, ConfigDict

from app.config import ConfigError, load_embedding_config, load_env_file, load_model_config
from evals.dataset import GOLD_PATH, Item, load_items
from evals.metrics import average, reciprocal_rank, recall
from evals.record import ROOT, RUNS_DIR
from evals.report import read_lines
from evals.run import FATAL_STATUS, append
from rag.chunk import Chunk, chunk_all
from rag.collect import load_sources
from rag.generate import PROMPT_DIR
from rag.llm import LLMClient, LLMError
from rag.retrieve import Hit, Retriever
from rag.toc import Sections, build_message, put_first, table_of_contents

OUTPUT_PATH = RUNS_DIR / "search-lab" / "llm.jsonl"
REPORT_PATH = ROOT / "reports" / "search_comparison.md"
CANDIDATES = 20
RRF_K = 60  # 순위 합치기(RRF)에서 흔히 쓰는 값이라 따로 조정하지 않았다.


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Queries(StrictModel):
    queries: list[str]


class Passage(StrictModel):
    passage: str


class Numbers(StrictModel):
    numbers: list[int]


# --- LLM 출력 모으기 ---


def build_inputs(item: Item, toc: list[str], candidates: list[Chunk]) -> dict[str, tuple[type[BaseModel], str]]:
    """방법별 (출력 형식, 사용자 메시지)"""
    question = f"<question>\n{item.question}\n</question>"
    paragraphs = "\n".join(f'<paragraph number="{n}">\n{c.text}\n</paragraph>' for n, c in enumerate(candidates, 1))
    return {
        "toc": (Sections, build_message(toc, item.question)),
        "terms": (Queries, question),
        "passage": (Passage, question),
        "select": (Numbers, f"{paragraphs}\n\n{question}"),
    }


def collect(items: list[Item], toc: list[str], retriever: Retriever, client: LLMClient) -> int:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    done = {(row["method"], row["id"]) for row in read_lines(OUTPUT_PATH) if not row["error"]}
    failed = 0
    for count, item in enumerate(items, 1):
        candidates = [hit.chunk for hit in retriever.search(item.question, CANDIDATES)]
        for method, (schema, content) in build_inputs(item, toc, candidates).items():
            if (method, item.id) in done:
                continue
            prompt = (PROMPT_DIR / f"search_{method}.md").read_text(encoding="utf-8")
            row = {"method": method, "id": item.id, "error": None}
            try:
                messages = [{"role": "system", "content": prompt}, {"role": "user", "content": content}]
                result = client.ask(messages, schema)
                row |= {"output": result.parsed.model_dump(), "llm_responses": result.responses}
            except LLMError as error:
                if error.status in FATAL_STATUS:
                    raise
                failed += 1
                row["error"] = str(error)
            if method == "select":
                row["candidates"] = [chunk.chunk_id for chunk in candidates]
            append(OUTPUT_PATH, row)
        print(f"  {count}/{len(items)} {item.id}")
    return failed


# --- 비교 ---


def fuse(rankings: list[list[Hit]]) -> list[Hit]:
    """여러 순위에서 고루 앞에 있는 청크를 위로 올린다(Reciprocal Rank Fusion)."""
    points: dict[str, float] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, 1):
            points[hit.chunk.chunk_id] = points.get(hit.chunk.chunk_id, 0) + 1 / (RRF_K + rank)
    return sorted(rankings[0], key=lambda hit: -points[hit.chunk.chunk_id])


def rank_by_method(item: Item, method: str, output: dict, toc: list[str], retriever: Retriever) -> list[Chunk]:
    def search(text: str) -> list[Hit]:
        return retriever.search(text, len(retriever.chunks))

    base = search(item.question)
    if method == "toc":
        hits = put_first(base, toc, output["sections"])
    elif method == "terms":
        hits = fuse([base, *[search(query) for query in output["queries"]]])
    elif method == "passage":
        hits = fuse([base, search(output["passage"])])
    elif method == "select":
        chosen = [base[number - 1] for number in dict.fromkeys(output["numbers"]) if 1 <= number <= CANDIDATES]
        hits = chosen + [hit for hit in base if hit not in chosen]
    else:
        hits = base
    return [hit.chunk for hit in hits]


def compare(items: list[Item], toc: list[str], retriever: Retriever, rows: list[dict]) -> str:
    outputs = {(row["method"], row["id"]): row["output"] for row in rows if not row["error"]}
    names = {
        "base": "지금 방식(임베딩)",
        "toc": "목차 보고 고르기",
        "terms": "용어 바꾸기",
        "passage": "예상 문장 쓰기",
        "select": "후보에서 고르기",
    }
    lines = [
        "# 검색 방법 비교",
        "",
        f"근거가 있는 Dev {len(items)}문항으로 비교했다. Test는 쓰지 않았다.",
        "규칙: Recall@10 → Recall@5 → LLM 호출이 적은 것. 결과를 보기 전에 정했다.",
        "",
        "| 방법 | 질문마다 LLM 호출 | Recall@5 | Recall@10 | MRR@5 | LLM 출력이 없는 문항 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method, name in names.items():
        # LLM 출력이 없는 문항은 지금 방식의 순위로 계산하고 개수를 밝힌다.
        missing = [item.id for item in items if method != "base" and (method, item.id) not in outputs]
        ranked = [
            rank_by_method(item, "base" if item.id in missing else method, outputs.get((method, item.id)), toc, retriever)
            for item in items
        ]
        pairs = list(zip(items, ranked))
        scores = [
            average([recall(item, chunks[:5]) for item, chunks in pairs]),
            average([recall(item, chunks[:10]) for item, chunks in pairs]),
            average([reciprocal_rank(item, chunks[:5]) for item, chunks in pairs]),
        ]
        cells = " | ".join(f"{score:.3f}" for score in scores)
        lines.append(f"| {name} | {int(method != 'base')} | {cells} | {len(missing)} |")
    lines += ["", f"문항이 {len(items)}개뿐이고 여러 방법을 시험했으므로, 최종 결론은 Test에서 낸다."]
    return "\n".join(lines) + "\n"


# --- 명령 ---


def main() -> int:
    parser = argparse.ArgumentParser(description="검색 방법 후보 시험")
    parser.add_argument("--compare", action="store_true", help="저장한 출력으로 비교만 한다")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")
    load_env_file()
    items = [item for item in load_items(GOLD_PATH) if item.split == "dev" and item.evidence]
    toc = table_of_contents(chunk_all(load_sources()))
    try:
        retriever = Retriever.load(load_embedding_config().model)
        if args.compare:
            report = compare(items, toc, retriever, read_lines(OUTPUT_PATH))
            REPORT_PATH.write_text(report, encoding="utf-8", newline="\n")
            print(report)
            return 0
        client = LLMClient(load_model_config("ANSWER"))
        print(f"예상 유료 호출: 방법 4개 × {len(items)}문항 = {4 * len(items)}회 (끝난 것은 빼고 부름)")
        failed = collect(items, toc, retriever, client)
    except (ConfigError, FileNotFoundError, LLMError) as error:
        print("오류:", error)
        return 1
    print(f"끝. 실패 {failed}건" + (" (같은 명령을 다시 실행하면 실패한 것만 부릅니다)" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
