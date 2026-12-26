"""후보 모델을 비교하고, 미리 정한 규칙으로 고른다.

python -m evals.select_models --target embedding

Test 문항은 쓰지 않는다. 답변 모델과 Judge 비교는 평가 하네스를 만든 뒤 추가한다.
"""

import argparse
import math
import sys
import time
from collections.abc import Callable
from statistics import mean

from app.config import ConfigError, load_embedding_config, load_env_file
from evals import record
from evals.dataset import GOLD_PATH, QUOTA, Item, check_counts, load_items
from evals.metrics import recall, reciprocal_rank
from rag.collect import SOURCES
from rag.retrieve import TOP_K, Retriever

# 결과를 보기 전에 정한 기준이다. 질문 1건이 이보다 오래 걸리면 상담에 쓰기 어렵다.
MAX_QUERY_SECONDS = 3.0
REPORT_PATH = record.ROOT / "reports" / "embedding_comparison.md"


# --- 비교할 문항 ---


def comparison_items(items: list[Item]) -> list[Item]:
    """근거가 있는 Dev 문항만 고른다. 검수 전이면 틀린 정답으로 모델을 고를 수 있어 멈춘다."""
    dev = [item for item in items if item.split == "dev"]
    waiting = [item.id for item in dev if not item.reviewed]
    missing = [problem for problem in check_counts(dev) if problem.startswith("dev")]
    if waiting or missing:
        planned = sum(count for (split, *_), count in QUOTA.items() if split == "dev")
        raise ValueError(f"Dev {planned}개를 모두 채우고 검수해야 합니다. 현재 {len(dev)}개, 검수 전 {len(waiting)}개입니다.")
    return [item for item in dev if item.evidence]


# --- 측정 ---


def measure(model: str, items: list[Item], load: Callable[[str], Retriever] = Retriever.load) -> dict:
    retriever = load(model)
    retriever.search("준비")  # 첫 호출에는 모델을 준비하는 시간이 섞이므로 재지 않는다.
    rows = []
    for item in items:
        start = time.perf_counter()
        hits = retriever.search(item.question)
        seconds = time.perf_counter() - start
        chunks = [hit.chunk for hit in hits]
        rows.append(
            {
                "id": item.id,
                "recall": recall(item, chunks),
                "reciprocal_rank": reciprocal_rank(item, chunks),
                "seconds": round(seconds, 3),
                "hits": [{"chunk_id": hit.chunk.chunk_id, "score": round(hit.score, 6)} for hit in hits],
            }
        )
    return {"model": model, "index": retriever.meta, "error": None, "rows": rows}


def measure_or_error(model: str, items: list[Item]) -> dict:
    try:
        return measure(model, items)
    except (MemoryError, RuntimeError) as error:  # torch의 메모리 부족은 RuntimeError로 온다.
        return {"model": model, "index": None, "error": f"{type(error).__name__}: {str(error)[:300]}", "rows": []}


def average(result: dict, key: str) -> float:
    return mean(row[key] for row in result["rows"])


# --- 선택 규칙 ---


def unusable(result: dict) -> str | None:
    if result["error"]:
        return "실행 중 오류가 났습니다"
    slowest = max(row["seconds"] for row in result["rows"])
    return f"질문 1건에 {slowest:.1f}초가 걸렸습니다" if slowest > MAX_QUERY_SECONDS else None


def choose(first: dict, second: dict) -> tuple[str, str]:
    """(고른 모델, 이유)를 돌려준다. 순서: 사용 가능 여부 → Recall@5 → MRR@5 → 1순위."""
    first_problem, second_problem = unusable(first), unusable(second)
    if first_problem and second_problem:
        raise ValueError(f"두 모델 모두 쓸 수 없습니다. 1순위: {first_problem}. 비교: {second_problem}.")
    if first_problem:
        return second["model"], f"1순위 모델은 {first_problem}"
    if second_problem:
        return first["model"], f"비교 모델은 {second_problem}"
    for key, name in {"recall": f"Recall@{TOP_K}", "reciprocal_rank": f"MRR@{TOP_K}"}.items():
        a, b = average(first, key), average(second, key)
        if not math.isclose(a, b, abs_tol=1e-9):
            winner = first if a > b else second
            return winner["model"], f"{name}가 더 높습니다 ({max(a, b):.3f} 대 {min(a, b):.3f})"
    return first["model"], f"Recall@{TOP_K}와 MRR@{TOP_K}가 같아 1순위 모델을 씁니다"


# --- 리포트 ---


def score_line(name: str, result: dict, ids: set[str]) -> str:
    rows = [row for row in result["rows"] if row["id"] in ids]
    if not rows:
        return f"| {name} | {result['model']} | 0 | N/A | N/A |"
    scores = [mean(row[key] for row in rows) for key in ("recall", "reciprocal_rank")]
    return f"| {name} | {result['model']} | {len(rows)} | {scores[0]:.3f} | {scores[1]:.3f} |"


def changed_lines(first: dict, second: dict, items: dict[str, Item]) -> list[str]:
    lines = []
    for a, b in zip(first["rows"], second["rows"]):
        if a["recall"] != b["recall"]:
            lines.append(f"| {a['id']} | {items[a['id']].question} | {a['recall']:.2f} | {b['recall']:.2f} |")
    return lines


def write_report(run: dict, items: list[Item]) -> str:
    first, second = run["results"]
    by_id = {item.id: item for item in items}
    # 공식 Q&A는 질문이 원문에 그대로 있어 찾기 쉽다. 점수가 높아 보일 수 있어 나눠서 보여준다.
    copied = {item.id for item in items if "Q&A" in item.author}
    groups = {"전체": set(by_id), "공식 Q&A 제외": set(by_id) - copied, "공식 Q&A": copied}
    scores = [score_line(name, result, ids) for name, ids in groups.items() for result in (first, second)]
    changed = [] if first["error"] or second["error"] else changed_lines(first, second, by_id)
    errors = [f"- 오류 {result['model']}: {result['error']}" for result in (first, second) if result["error"]]
    times = [
        f"- 가장 오래 걸린 질문 {result['model']}: {max(row['seconds'] for row in result['rows']):.2f}초"
        for result in (first, second)
        if result["rows"]
    ]
    lines = [
        "# 임베딩 모델 비교",
        "",
        f"- 실행 ID: `{run['run_id']}`",
        f"- 문항: Dev에서 근거가 있는 {len(items)}개. Test는 쓰지 않았다.",
        f"- 규칙: 실행 가능 여부 → Recall@{TOP_K} → MRR@{TOP_K} → 1순위. 결과를 보기 전에 정했다.",
        f"- **선택: {run['chosen']}**. {run['reason']}.",
        *times,
        *errors,
        "",
        f"| 문항 | 모델 | 문항 수 | Recall@{TOP_K} | MRR@{TOP_K} |",
        "|---|---|---:|---:|---:|",
        *scores,
        "",
        f"## Recall@{TOP_K}가 다른 문항 {len(changed)}개",
        "",
        *(["| ID | 질문 | 1순위 | 비교 |", "|---|---|---:|---:|", *changed] if changed else ["없음"]),
        "",
        f"문항이 {len(items)}개뿐이라 작은 차이로 어느 모델이 더 낫다고 단정할 수 없다.",
    ]
    return "\n".join(lines) + "\n"


def compare_embeddings() -> None:
    config = load_embedding_config()
    if config.compare_model is None:
        raise ConfigError("COMPARE_EMBEDDING_MODEL이 비어 있어 비교할 수 없습니다.")
    items = comparison_items(load_items(GOLD_PATH))
    run = record.conditions("embedding", [GOLD_PATH, SOURCES])
    run["results"] = [measure_or_error(model, items) for model in (config.model, config.compare_model)]
    run["chosen"], run["reason"] = choose(*run["results"])
    path = record.save(run)
    report = write_report(run, items)
    REPORT_PATH.write_text(report, encoding="utf-8", newline="\n")
    print(report)
    print("원본 기록:", path.relative_to(record.ROOT).as_posix())


def main() -> int:
    parser = argparse.ArgumentParser(description="후보 모델 비교")
    parser.add_argument("--target", choices=["embedding"], required=True)
    parser.parse_args()
    sys.stdout.reconfigure(errors="replace")
    load_env_file()
    try:
        compare_embeddings()
    except (ConfigError, FileNotFoundError, ValueError) as error:
        print("오류:", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
