"""답변 방법을 연습용 100문항에서 비교한다. 저장된 검색 결과를 다시 써서 답변 단계의 차이만 본다.

python -m evals.answer_lab run --variant v4    유료 호출 약 100회와 채점 약 290회
python -m evals.answer_lab report              저장한 결과로 표를 만든다

연습용은 Dev 30문항과, 결론을 이미 낸 옛 Test 70문항이다. 여기서 고른 방법이 정말 나은지는 새 Test로 확인한다.
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import median

from app.config import ConfigError, load_env_file, load_model_config
from evals import record
from evals.compare import bootstrap_interval
from evals.dataset import Item
from evals.judge import Judge
from evals.metrics import average
from evals.report import REPORT_DIR, load_run, read_latest, read_lines
from evals.run import append
from rag.chunk import Chunk
from rag.generate import Answerer
from rag.llm import LLMClient, LLMError
from rag.retrieve import Hit, SearchResult

SOURCES = ("dev-search_v2-prompt_v3-20261227-153221", "test-search_v2-prompt_v3-20261227-170042")
BASELINE = "v3"
# 이름: (프롬프트 버전, 답변 모델에 더 보낼 설정)
VARIANTS = {
    "v4": ("v4", {}),
    "v5": ("v5", {}),
    "v4-medium": ("v4", {"reasoning_effort": "medium"}),
    "v5-medium": ("v5", {"reasoning_effort": "medium"}),
}
FOLDER = record.RUNS_DIR / "answer-lab"
WORKERS = 8


class SavedRetriever:
    """처음 실행에서 찾은 청크를 그대로 돌려준다."""

    def __init__(self, hits: dict[str, list[Hit]]):
        self._hits = hits

    def find(self, question: str) -> SearchResult:
        return SearchResult(self._hits[question])


def load_practice(folder: Path = record.RUNS_DIR) -> tuple[list[Item], dict[str, list[Hit]], dict[str, dict]]:
    """문항, 질문별 검색 결과, 지금 방법(v3)의 점수를 읽는다."""
    items, hits, baseline = [], {}, {}
    for run_id in SOURCES:
        _, run_items, rows = load_run(folder / run_id)
        chunks = {row["chunk_id"]: Chunk(**row) for row in read_lines(folder / run_id / "chunks.jsonl")}
        answers = read_latest(folder / run_id / "answers.jsonl")
        items += run_items
        for item in run_items:
            saved = answers[item.id, 1]["hits"]
            hits[item.question] = [Hit(chunks[hit["chunk_id"]], hit["score"]) for hit in saved]
        for row in rows:
            if row["repeat"] == 1:
                baseline[row["item"].id] = {
                    "action": row["action"],
                    "criteria": [criterion["verdict"] for criterion in row["criteria"]],
                    "length": len(row["message"]),
                }
    return items, hits, baseline


def answer_and_judge(item: Item, answerer: Answerer, judge: Judge) -> dict:
    result = answerer.answer(item.question)
    judged = judge.judge(item, result.response.message, None)
    return {
        "response": result.response.model_dump(),
        "rejections": result.rejections,
        "criteria": judged["criteria"],
        "llm_responses": result.llm_responses,
        "judge_responses": judged["llm_responses"],
    }


def run_variant(path: Path, items: list[Item], answerer: Answerer, judge: Judge) -> int:
    """끝나는 대로 저장하므로, 끊기거나 실패하면 같은 명령으로 남은 것만 한다."""
    done = {key for key, _ in read_latest(path)}
    todo = [item for item in items if item.id not in done]
    calls = sum(1 + len(item.criteria) for item in todo)
    print(f"예상 유료 호출: {calls}회")
    failed = 0
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = {pool.submit(answer_and_judge, item, answerer, judge): item.id for item in todo}
        for future in as_completed(futures):
            try:
                append(path, future.result() | {"id": futures[future], "repeat": 1})
            except LLMError as error:
                failed += 1
                print(f"  {futures[future]} 오류: {error}")
    return failed


# --- 리포트 ---


def to_scores(rows: dict[tuple[str, int], dict]) -> dict[str, dict]:
    return {
        item_id: {
            "action": row["response"]["action"],
            "criteria": [criterion["verdict"] for criterion in row["criteria"]],
            "length": len(row["response"]["message"]),
        }
        for (item_id, _), row in rows.items()
    }


def criteria_rate(score: dict) -> float:
    return score["criteria"].count("예") / len(score["criteria"])


def score_line(name: str, items: list[Item], scores: dict[str, dict], baseline: dict[str, dict]) -> str:
    def right(expected: set[str]) -> str:
        chosen = [item for item in items if item.expected_action in expected]
        return f"{sum(scores[item.id]['action'] == item.expected_action for item in chosen)}/{len(chosen)}"

    def rate(kind: str | None) -> str:
        chosen = [item for item in items if kind in (None, item.type)]
        return f"{average([criteria_rate(scores[item.id]) for item in chosen]):.3f}"

    change = [criteria_rate(scores[item.id]) - criteria_rate(baseline[item.id]) for item in items]
    low, high = bootstrap_interval(change) if any(change) else (0.0, 0.0)
    cells = [
        right({"answer"}), right({"clarify"}), right({"insufficient"}),
        rate(None), f"{average(change):+.3f} ({low:+.3f}~{high:+.3f})", rate("ambiguous"), rate("colloquial"), rate("reasoning"),
        f"{median(score['length'] for score in scores.values()):.0f}자",
    ]
    return f"| {name} | {' | '.join(cells)} |"


def write_report(items: list[Item], baseline: dict[str, dict], results: dict[str, dict]) -> str:
    return "\n".join([
        "# 답변 방법 비교 (연습용 100문항)",
        "",
        "검색 결과는 모두 같고, 문항마다 한 번만 생성했다. 괄호는 지금 방법(v3)과의 차이의 95% 구간이다.",
        "",
        "| 방법 | 답하기 행동 | 되묻기 행동 | 거부 행동 | 수용기준 | v3와의 차이 | 모호한 질문 | 구어체 | 추론 | 글 길이 중앙값 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *[score_line(name, items, scores, baseline) for name, scores in {BASELINE: baseline, **results}.items()],
        "",
        "v4와 v5는 이 문항들의 실패를 읽고 고친 안내문이라, 점수가 실제보다 높게 나온다. 결론은 새 Test로만 낸다.",
        "",
    ])


def main() -> int:
    parser = argparse.ArgumentParser(description="답변 방법 비교")
    parser.add_argument("command", choices=["run", "report"])
    parser.add_argument("--variant", choices=list(VARIANTS))
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")
    load_env_file()
    items, hits, baseline = load_practice()
    try:
        if args.command == "run":
            prompt, options = VARIANTS[args.variant]
            FOLDER.mkdir(parents=True, exist_ok=True)
            answerer = Answerer(
                SavedRetriever(hits), LLMClient(load_model_config("ANSWER"), options=options), prompt
            )
            failed = run_variant(
                FOLDER / f"{args.variant}.jsonl", items, answerer, Judge(LLMClient(load_model_config("JUDGE")))
            )
            print(f"{args.variant}: 실패 {failed}건")
            return 1 if failed else 0
    except (ConfigError, KeyError) as error:
        print("오류:", error)
        return 1
    saved = {name: read_latest(FOLDER / f"{name}.jsonl") for name in VARIANTS if (FOLDER / f"{name}.jsonl").exists()}
    # 다 끝나지 않은 결과로 비교하면 쉬운 문항만 들어 있을 수 있어 뺀다.
    results = {name: to_scores(rows) for name, rows in saved.items() if len(rows) == len(items)}
    report = write_report(items, baseline, results)
    (REPORT_DIR / "answer_comparison.md").write_text(report, encoding="utf-8", newline="\n")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
