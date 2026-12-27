"""개선 전후 답변 10쌍의 한국어 사용성을 사람이 채점한다. API는 호출하지 않는다.

python -m evals.usability sample --before 실행ID --after 실행ID    data/labels/usability.csv를 만든다
python -m evals.usability report                                   채점이 끝난 뒤 점수를 정리한다
"""

import argparse
import csv
import random
import sys
from pathlib import Path

from evals.human import LABEL_DIR, SEED
from evals.metrics import average
from evals.record import RUNS_DIR
from evals.report import JUDGED_REPEAT, REPORT_DIR, load_run, show

PATH = LABEL_DIR / "usability.csv"
# 기대 행동별 문항 수. Test의 비율(44, 13, 13)과 비슷하게 정했다.
SIZES = {"answer": 6, "clarify": 2, "insufficient": 2}
SCALES = {"easy": "이해하기 쉬움", "next_step": "다음 행동 안내", "tone": "말투"}
COLUMNS = ["version", "item_id", "question", "answer", *SCALES]


def first_answers(rows: list[dict]) -> dict[str, dict]:
    return {row["item"].id: row for row in rows if row["answered"] and row["repeat"] == JUDGED_REPEAT}


def draw_pairs(before: list[dict], after: list[dict]) -> list[dict]:
    """한 쌍이 두 줄이다. 어느 쪽이 먼저 나올지는 쌍마다 섞어 순서로 버전을 짐작하지 못하게 한다."""
    rng = random.Random(SEED)
    old, new = first_answers(before), first_answers(after)
    ids = []
    for action, size in SIZES.items():
        ids += rng.sample([key for key, row in old.items() if key in new and row["item"].expected_action == action], size)
    rng.shuffle(ids)
    lines = []
    for item_id in ids:
        pair = [("before", old[item_id]), ("after", new[item_id])]
        rng.shuffle(pair)
        for version, row in pair:
            base = {"version": version, "item_id": item_id, "question": row["item"].question, "answer": row["message"]}
            lines.append(base | dict.fromkeys(SCALES, ""))
    return lines


def write_pairs(path: Path, lines: list[dict]) -> None:
    if path.exists():
        raise ValueError(f"이미 있는 파일입니다. 채점한 값을 지우지 않도록 덮어쓰지 않습니다: {path.name}")
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(lines)


def read_pairs(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        lines = list(csv.DictReader(file))
    if wrong := [str(n) for n, line in enumerate(lines, 2) if any(line[key] not in ("1", "2", "3") for key in SCALES)]:
        raise ValueError(f"점수 칸에 1, 2, 3만 써야 합니다. 확인할 줄: {', '.join(wrong)}")
    return lines


def write_usability(lines: list[dict]) -> str:
    scores = {(line["version"], line["item_id"]): line for line in lines}
    ids = list(dict.fromkeys(line["item_id"] for line in lines))
    report = [
        "# 한국어 사용성 (전후 답변 10쌍, 사람 채점 1~3점)",
        "",
        "한 사람이 10쌍만 채점한 결과라 경향만 본다. 나아졌다고 단정하는 근거로 쓰지 않는다.",
        "",
        "| 항목 | 전 | 후 | 좋아진 쌍 | 같은 쌍 | 나빠진 쌍 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, name in SCALES.items():
        old, new = [[int(scores[version, item_id][key]) for item_id in ids] for version in ("before", "after")]
        better, worse = sum(b > a for a, b in zip(old, new)), sum(b < a for a, b in zip(old, new))
        report.append(
            f"| {name} | {show(average(old))} | {show(average(new))} | {better} | {len(ids) - better - worse} | {worse} |"
        )
    return "\n".join([*report, ""])


def main() -> int:
    parser = argparse.ArgumentParser(description="한국어 사용성 채점")
    parser.add_argument("command", choices=["sample", "report"])
    parser.add_argument("--before", metavar="실행ID", help="sample에서 필요")
    parser.add_argument("--after", metavar="실행ID", help="sample에서 필요")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")
    try:
        if args.command == "sample":
            if not (args.before and args.after):
                raise ValueError("--before와 --after가 모두 필요합니다.")
            before, after = [load_run(RUNS_DIR / run_id)[2] for run_id in (args.before, args.after)]
            write_pairs(PATH, draw_pairs(before, after))
            print(f"10쌍을 뽑았습니다. {PATH.name}의 점수 칸에 1~3을 쓰세요.")
        else:
            report = write_usability(read_pairs(PATH))
            (REPORT_DIR / "usability.md").write_text(report, encoding="utf-8", newline="\n")
            print(report)
    except (FileNotFoundError, ValueError) as error:
        print("오류:", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
