"""사람이 채점할 표본을 뽑고, Judge와 얼마나 일치하는지 계산한다.

python -m evals.human sample --purpose tune --run 실행ID    data/labels/tune.csv를 만든다
python -m evals.human agree --purpose tune                  채점이 끝난 뒤 일치도를 계산한다

tune은 Judge를 고르고 프롬프트를 다듬는 용도(Dev), report는 최종 일치도를 보고하는 용도(Test)다.
"""

import argparse
import csv
import random
import sys
from pathlib import Path

from evals.metrics import cohen_kappa, yes_rate
from evals.record import ROOT, RUNS_DIR
from evals.report import REPORT_DIR, load_run, show

LABEL_DIR = ROOT / "data" / "labels"
SEED = 42
RESAMPLES = 10_000
# 용도별로 채점할 (수용기준, 주장)의 수. 결과를 보기 전에 정했다.
SAMPLE_SIZES = {"tune": (24, 16), "report": (36, 24)}
COLUMNS = ["run_id", "item_id", "kind", "number", "question", "answer", "target", "documents", "human"]


# --- 표본 ---


def collect_targets(run_id: str, rows: list[dict]) -> dict[str, list[dict]]:
    """Judge가 판정한 것을 모두 모은다. Judge의 판정은 넣지 않는다. 보고 나면 사람의 판단이 끌려간다."""
    targets = {"criterion": [], "claim": []}
    for row in rows:
        if not row["judged"]:
            continue
        item = row["item"]
        base = {"run_id": run_id, "item_id": item.id, "question": item.question, "answer": row["message"], "human": ""}
        for number, criterion in enumerate(item.criteria):
            targets["criterion"].append(
                base | {"kind": "criterion", "number": number, "target": criterion.text, "documents": ""}
            )
        for number, claim in enumerate(row["claims"] or []):
            documents = "\n\n".join(row["documents"])
            targets["claim"].append(
                base | {"kind": "claim", "number": number, "target": claim["claim"], "documents": documents}
            )
    return targets


def draw_sample(targets: dict[str, list[dict]], sizes: tuple[int, int]) -> list[dict]:
    rng = random.Random(SEED)
    sample = []
    for (kind, candidates), size in zip(targets.items(), sizes):
        if len(candidates) < size:
            raise ValueError(f"{kind}이 {size}개 필요하지만 {len(candidates)}개뿐입니다.")
        sample += rng.sample(candidates, size)
    rng.shuffle(sample)
    return sample


def write_labels(path: Path, sample: list[dict]) -> None:
    if path.exists():
        raise ValueError(f"이미 있는 파일입니다. 채점한 값을 지우지 않도록 덮어쓰지 않습니다: {path.name}")
    # utf-8-sig: 엑셀에서 열어도 한글이 깨지지 않는다.
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sample)


# --- 일치도 ---


def read_labels(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        labels = list(csv.DictReader(file))
    for row in labels:
        row["human"] = row["human"].strip()
    # 둘째 줄이 첫 문항이므로, 엑셀에서 보이는 줄 번호로 알려 준다.
    if wrong := [str(line) for line, row in enumerate(labels, 2) if row["human"] not in ("예", "아니오")]:
        raise ValueError(f"human 칸에 '예' 또는 '아니오'만 써야 합니다. 확인할 줄: {', '.join(wrong)}")
    return labels


def judge_verdict(row: dict, label: dict) -> dict:
    verdicts = row["criteria"] if label["kind"] == "criterion" else row["claims"]
    return verdicts[int(label["number"])]


def kappa_interval(human: list[str], judge: list[str]) -> tuple[float, float] | None:
    """문항을 다시 뽑아 구한 kappa의 95% 구간. 표본이 작아 점 하나만 쓰면 정확해 보인다."""
    rng = random.Random(SEED)
    pairs = list(zip(human, judge, strict=True))
    values = []
    for _ in range(RESAMPLES):
        drawn = rng.choices(pairs, k=len(pairs))
        value = cohen_kappa([a for a, _ in drawn], [b for _, b in drawn])
        if value is not None:
            values.append(value)
    if not values:
        return None
    values.sort()
    return values[int(len(values) * 0.025)], values[int(len(values) * 0.975) - 1]


def agreement_line(name: str, compared: list[dict]) -> str:
    human, judge = [row["human"] for row in compared], [row["judge"] for row in compared]
    agreed = sum(a == b for a, b in zip(human, judge))
    interval = kappa_interval(human, judge)
    interval_text = f"{interval[0]:.2f}~{interval[1]:.2f}" if interval else "N/A"
    counts = f"{agreed}/{len(compared)}"
    return f"| {name} | {counts} | {show(cohen_kappa(human, judge))} | {interval_text} | {show(yes_rate(human))} | {show(yes_rate(judge))} |"


def write_agreement(purpose: str, compared: list[dict]) -> str:
    different = [row for row in compared if row["human"] != row["judge"]]
    lines = [
        f"# Judge와 사람의 일치도 ({purpose})",
        "",
        "| 대상 | 일치 | kappa | 95% 구간 | 사람의 예 비율 | Judge의 예 비율 |",
        "|---|---:|---:|---:|---:|---:|",
        agreement_line("전체", compared),
        *[
            agreement_line(name, [row for row in compared if row["kind"] == kind])
            for kind, name in {"criterion": "수용기준", "claim": "근거 충실성"}.items()
        ],
        "",
        "목표는 kappa 0.6 이상이다. 한쪽 답만 있으면 kappa를 계산할 수 없어 N/A로 쓴다.",
        "",
        f"## 다르게 판정한 {len(different)}건",
        "",
    ]
    for row in different:
        lines += [
            f"### {row['item_id']} ({row['kind']})",
            "",
            f"- 판정 대상: {row['target']}",
            f"- 사람: {row['human']}, Judge: {row['judge']}",
            f"- Judge가 본 구절: {row['judge_evidence'] or '없음'}",
            "",
        ]
    return "\n".join(lines if different else [*lines, "없음", ""])


def compare_with_judge(labels: list[dict]) -> list[dict]:
    run_id = labels[0]["run_id"]
    _, _, rows = load_run(RUNS_DIR / run_id)
    judged = {row["item"].id: row for row in rows if row["judged"]}
    compared = []
    for label in labels:
        verdict = judge_verdict(judged[label["item_id"]], label)
        evidence = verdict.get("quote", verdict.get("evidence"))
        compared.append(label | {"judge": verdict["verdict"], "judge_evidence": evidence})
    return compared


# --- 명령 ---


def main() -> int:
    parser = argparse.ArgumentParser(description="사람 채점")
    parser.add_argument("command", choices=["sample", "agree"])
    parser.add_argument("--purpose", choices=list(SAMPLE_SIZES), required=True)
    parser.add_argument("--run", metavar="실행ID", help="sample에서 필요")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")
    path = LABEL_DIR / f"{args.purpose}.csv"
    try:
        if args.command == "sample":
            if not args.run:
                raise ValueError("--run 실행ID가 필요합니다.")
            _, _, rows = load_run(RUNS_DIR / args.run)
            sample = draw_sample(collect_targets(args.run, rows), SAMPLE_SIZES[args.purpose])
            write_labels(path, sample)
            print(f"{len(sample)}건을 뽑았습니다. {path.name}의 human 칸에 '예' 또는 '아니오'를 쓰세요.")
        else:
            report = write_agreement(args.purpose, compare_with_judge(read_labels(path)))
            (REPORT_DIR / f"judge_{args.purpose}.md").write_text(report, encoding="utf-8", newline="\n")
            print(report)
    except (FileNotFoundError, ValueError) as error:
        print("오류:", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
