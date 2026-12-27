"""같은 답변을 다시 채점해도 판정이 같은지 확인한다. 보고용 60건 중 수용기준 15건을 쓴다.

python -m evals.stability sample    사람이 다시 채점할 data/labels/repeat.csv를 만든다
python -m evals.stability judge     같은 15건을 Judge가 3회씩 판정한다 (유료 호출 45회)
python -m evals.stability agree     사람의 첫 채점과 재채점을 비교한다

근거 충실성은 넣지 않는다. Judge가 답변을 주장으로 나누는 방식이 매번 달라 같은 주장끼리 짝지을 수 없다.
"""

import argparse
import json
import random
import sys
from pathlib import Path

from app.config import ConfigError, load_env_file, load_model_config
from evals import record
from evals.dataset import GOLD_PATH, Item, load_items
from evals.freeze import check_frozen
from evals.human import LABEL_DIR, SEED, agreement_line, read_labels, write_labels
from evals.judge import CRITERION_PROMPT, Judge
from evals.report import REPORT_DIR, read_latest
from evals.run import append
from rag.llm import LLMClient, LLMError

SIZE = 15
ROUNDS = 3
TARGET = 0.9
FOLDER = record.RUNS_DIR / "judge-repeat"


def label_key(label: dict) -> str:
    return f"{label['item_id']}-{label['number']}"


def pick_labels(labels: list[dict]) -> list[dict]:
    """seed가 같아 언제 뽑아도 같은 15건이다. 뽑는 순서도 섞이므로 첫 채점의 순서와 다르다."""
    return random.Random(SEED).sample([label for label in labels if label["kind"] == "criterion"], SIZE)


# --- Judge ---


def judge_once(judge: Judge, item: Item, label: dict) -> dict:
    # 기준 하나만 남겨 호출을 한 번으로 줄인다. Judge는 원래 기준을 하나씩 따로 판정하므로 조건은 같다.
    one = item.model_copy(update={"criteria": [item.criteria[int(label["number"])]]})
    result = judge.judge(one, label["answer"], None)
    return result["criteria"][0] | {"llm_responses": result["llm_responses"]}


def run_judge(folder: Path, labels: list[dict], items: dict[str, Item], judge: Judge) -> None:
    """한 건이 끝날 때마다 저장하므로, 끊기면 같은 명령으로 이어서 한다."""
    path = folder / "verdicts.jsonl"
    done = read_latest(path)
    for number in range(1, ROUNDS + 1):
        for label in labels:
            key = label_key(label)
            if (key, number) in done:
                continue
            verdict = judge_once(judge, items[label["item_id"]], label)
            append(path, {"id": key, "repeat": number, "verdict": verdict["verdict"], "detail": verdict})
            print(f"  {number}회차 {key}")


def write_stability(labels: list[dict], verdicts: dict[tuple[str, int], dict]) -> str:
    lines, same = [], 0
    for label in labels:
        key = label_key(label)
        rounds = [verdicts[key, number]["verdict"] for number in range(1, ROUNDS + 1)]
        same += len(set(rounds)) == 1
        lines.append(f"| {key} | {' | '.join(rounds)} | {label['human']} |")
    result = "달성" if same / len(labels) >= TARGET else "미달"
    header = " | ".join(f"{number}회" for number in range(1, ROUNDS + 1))
    return "\n".join([
        "# Judge가 같은 답변을 매번 똑같이 판정하는가",
        "",
        f"{ROUNDS}회 판정이 모두 같은 것은 {len(labels)}건 중 {same}건({same / len(labels):.1%})이다. "
        f"목표 {TARGET:.0%} 이상: {result}",
        "",
        "수용기준만 확인했다. 근거 충실성은 주장을 나누는 방식이 매번 달라 짝지을 수 없어 뺐다.",
        "",
        f"| 문항-기준 | {header} | 사람 |",
        f"|---|{'---|' * (ROUNDS + 1)}",
        *lines,
        "",
    ])


def judge_command(labels: list[dict]) -> str:
    config = load_model_config("JUDGE")
    meta = record.conditions("judge-repeat", [CRITERION_PROMPT]) | {"models": {"judge": config.model}}
    check_frozen(meta)
    FOLDER.mkdir(parents=True, exist_ok=True)
    text = json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    (FOLDER / "run.json").write_text(text, encoding="utf-8", newline="\n")
    print(f"예상 유료 호출: 최대 {SIZE * ROUNDS}회")
    items = {item.id: item for item in load_items(GOLD_PATH)}
    run_judge(FOLDER, labels, items, Judge(LLMClient(config)))
    return write_stability(labels, read_latest(FOLDER / "verdicts.jsonl"))


# --- 사람 ---


def write_self_agreement(first: list[dict], second: list[dict]) -> str:
    """agreement_line은 human과 judge를 비교하므로, 재채점한 값을 judge 자리에 넣는다."""
    answers = {label_key(label): label["human"] for label in second}
    pairs = [label | {"judge": answers[label_key(label)]} for label in first]
    changed = [label_key(pair) for pair in pairs if pair["human"] != pair["judge"]]
    return "\n".join([
        "# 같은 사람이 다시 채점하면 같은가",
        "",
        "| 대상 | 일치 | kappa | 95% 구간 | 첫 채점의 예 비율 | 재채점의 예 비율 |",
        "|---|---:|---:|---:|---:|---:|",
        agreement_line("수용기준", pairs),
        "",
        f"다르게 채점한 것: {', '.join(changed) or '없음'}",
        "",
    ])


# --- 명령 ---


def main() -> int:
    parser = argparse.ArgumentParser(description="재채점 일치도")
    parser.add_argument("command", choices=["sample", "judge", "agree"])
    command = parser.parse_args().command
    sys.stdout.reconfigure(errors="replace")
    load_env_file()
    try:
        labels = pick_labels(read_labels(LABEL_DIR / "report.csv"))
        if command == "sample":
            write_labels(LABEL_DIR / "repeat.csv", [label | {"human": ""} for label in labels])
            print(f"{SIZE}건을 뽑았습니다. repeat.csv의 human 칸에 '예' 또는 '아니오'를 쓰세요.")
            return 0
        if command == "judge":
            name, report = "judge_repeat.md", judge_command(labels)
        else:
            name, report = "human_repeat.md", write_self_agreement(labels, read_labels(LABEL_DIR / "repeat.csv"))
    except (ConfigError, FileNotFoundError, ValueError, LLMError) as error:
        print("오류:", error)
        return 1
    (REPORT_DIR / name).write_text(report, encoding="utf-8", newline="\n")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
