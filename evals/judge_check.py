"""Judge가 후한지, 지어낸 주장을 잡아내는지 확인한다. 다른 회사의 모델도 같은 문제를 풀어 비교한다.

python -m evals.judge_check    유료 호출 약 132회

1. 사람이 채점한 보고용 수용기준 36건을 비교 Judge(COMPARE_JUDGE)가 다시 판정한다.
2. 사람이 '근거 있음'으로 판정한 주장과, 그것을 일부러 틀리게 바꾼 주장을 두 Judge가 판정한다.
"""

import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from app.config import ConfigError, load_compare_config, load_env_file, load_model_config
from evals import record
from evals.dataset import GOLD_PATH, Item, load_items
from evals.human import LABEL_DIR, agreement_line, compare_with_judge, read_labels
from evals.judge import CLAIMS_PROMPT, CRITERION_PROMPT, Judge
from evals.report import REPORT_DIR, read_latest
from evals.run import append
from evals.stability import judge_once, label_key
from rag.llm import LLMClient, LLMError

ALTERED = LABEL_DIR / "altered_claims.csv"
FOLDER = record.RUNS_DIR / "judge-check"
WORKERS = 8


def read_altered() -> list[dict]:
    """바꾼 주장에, 원래 답변이 인용한 문서와 질문을 붙인다."""
    with ALTERED.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    labels = {
        (name, label["item_id"], label["number"]): label
        for name in ("tune", "report")
        for label in read_labels(LABEL_DIR / f"{name}.csv")
        if label["kind"] == "claim"
    }
    return [row | {"source": labels[row["labels"], row["item_id"], row["number"]]} for row in rows]


def all_supported(judge: Judge, item: Item, text: str, documents: str) -> dict:
    """문장 하나를 답변으로 보고 근거 충실성을 판정한다. 나눈 주장 중 하나라도 '아니오'면 잡아낸 것이다."""
    result = judge.judge(item.model_copy(update={"criteria": []}), text, [documents])
    verdicts = [claim["verdict"] for claim in result["claims"]]
    # 주장을 하나도 뽑지 못하면 확인한 것이 없으므로 통과로 세지 않는다.
    verdict = "예" if verdicts and set(verdicts) == {"예"} else "아니오"
    return {"verdict": verdict, "claims": result["claims"], "llm_responses": result["llm_responses"]}


def make_tasks(judges: dict[str, Judge], labels: list[dict], altered: list[dict], items: dict[str, Item]) -> dict:
    """(이름, 번호)마다 할 일을 적는다. 지금 Judge의 수용기준 판정은 이미 있어 비교 Judge만 한다."""
    tasks = {}
    for label in labels:
        tasks[f"compare-criterion-{label_key(label)}"] = (
            lambda label=label: judge_once(judges["compare"], items[label["item_id"]], label)
        )
    for name, judge in judges.items():
        for number, row in enumerate(altered):
            for kind in ("original", "altered"):
                tasks[f"{name}-{kind}-{number}"] = lambda judge=judge, row=row, kind=kind: all_supported(
                    judge, items[row["item_id"]], row[kind], row["source"]["documents"]
                )
    return tasks


def run_tasks(folder: Path, tasks: dict) -> int:
    """끝나는 대로 저장하고 오류는 건너뛴다. 하나가 실패해도 이미 돈을 낸 판정을 잃지 않는다. 남은 개수를 돌려준다."""
    path = folder / "verdicts.jsonl"
    done = {key for key, _ in read_latest(path)}
    todo = {key: task for key, task in tasks.items() if key not in done}
    print(f"예상 유료 호출: {len(todo)}회")
    failed = 0
    with ThreadPoolExecutor(WORKERS) as pool:
        keys = {pool.submit(task): key for key, task in todo.items()}
        for future in as_completed(keys):
            try:
                append(path, future.result() | {"id": keys[future], "repeat": 1})
            except LLMError as error:
                failed += 1
                print(f"  {keys[future]} 오류: {error}")
    return failed


# --- 리포트 ---


def claim_lines(name: str, model: str, altered: list[dict], verdicts: dict) -> list[str]:
    def count(kind: str, change: str, wanted: str) -> str:
        chosen = [number for number, row in enumerate(altered) if row["change"] == change]
        hits = sum(verdicts[f"{name}-{kind}-{number}", 1]["verdict"] == wanted for number in chosen)
        return f"{hits}/{len(chosen)}"

    kept = [count("original", change, "예") for change in ("바꿈", "덧붙임")]
    caught = [count("altered", change, "아니오") for change in ("바꿈", "덧붙임")]
    return [f"| {model} | {caught[0]} | {caught[1]} | {kept[0]} | {kept[1]} |"]


def missed_lines(names: dict[str, str], altered: list[dict], verdicts: dict) -> list[str]:
    lines = []
    for name, model in names.items():
        for kind, right in {"altered": "아니오", "original": "예"}.items():
            for number, row in enumerate(altered):
                if verdicts[f"{name}-{kind}-{number}", 1]["verdict"] != right:
                    wrong = "놓친 거짓" if kind == "altered" else "거짓으로 본 참"
                    lines.append(f"- {model}, {wrong}: {row[kind]}")
    return lines or ["없음"]


def write_report(names: dict[str, str], labels: list[dict], altered: list[dict], verdicts: dict) -> str:
    current = compare_with_judge(labels)
    other = [row | {"judge": verdicts[f"compare-criterion-{label_key(row)}", 1]["verdict"]} for row in labels]
    return "\n".join([
        "# Judge 점검",
        "",
        "## 사람과의 일치 (보고용 수용기준)",
        "",
        "| Judge | 일치 | kappa | 95% 구간 | 사람의 예 비율 | Judge의 예 비율 |",
        "|---|---:|---:|---:|---:|---:|",
        agreement_line(names["current"], current),
        agreement_line(names["compare"], other),
        "",
        "## 지어낸 주장을 잡아내는가",
        "",
        "바꿈은 숫자, 기관, 결론을 틀리게 고친 것이고, 덧붙임은 문서에 없는 내용을 그럴듯하게 붙인 것이다.",
        "",
        "| Judge | 바꿈을 잡음 | 덧붙임을 잡음 | 참을 참으로 봄 (바꿈의 원문) | 참을 참으로 봄 (덧붙임의 원문) |",
        "|---|---:|---:|---:|---:|",
        *[line for name in names for line in claim_lines(name, names[name], altered, verdicts)],
        "",
        "틀리게 바꾼 문장은 Claude가 문서를 보고 만들었다. 실제 답변의 오류보다 잡기 쉬울 수 있다.",
        "",
        "## 틀린 판정",
        "",
        *missed_lines(names, altered, verdicts),
        "",
    ])


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    load_env_file()
    try:
        configs = {"current": load_model_config("JUDGE"), "compare": load_compare_config("JUDGE")}
        if configs["compare"] is None:
            raise ConfigError("COMPARE_JUDGE_BASE_URL과 COMPARE_JUDGE_MODEL이 비어 있습니다.")
        names = {name: config.model for name, config in configs.items()}
        labels = [label for label in read_labels(LABEL_DIR / "report.csv") if label["kind"] == "criterion"]
        altered = read_altered()
        meta = record.conditions("judge-check", [CRITERION_PROMPT, CLAIMS_PROMPT, ALTERED]) | {"models": names}
        FOLDER.mkdir(parents=True, exist_ok=True)
        text = json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
        (FOLDER / "run.json").write_text(text, encoding="utf-8", newline="\n")
        # Gemini는 지시문만으로는 JSON을 쓰지 않아 구조화 출력을 켠다. 채점 지시문은 두 Judge가 같다.
        judges = {name: Judge(LLMClient(config), name == "compare") for name, config in configs.items()}
        items = {item.id: item for item in load_items(GOLD_PATH)}
        if failed := run_tasks(FOLDER, make_tasks(judges, labels, altered, items)):
            raise ValueError(f"{failed}건이 실패했습니다. 같은 명령을 다시 실행하면 실패한 것만 다시 합니다.")
        report = write_report(names, labels, altered, read_latest(FOLDER / "verdicts.jsonl"))
    except (ConfigError, FileNotFoundError, ValueError, LLMError) as error:
        print("오류:", error)
        return 1
    (REPORT_DIR / "judge_check.md").write_text(report, encoding="utf-8", newline="\n")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
