"""두 실행을 문항별로 짝지어 비교한다. API는 호출하지 않는다.

python -m evals.compare --before 실행ID --after 실행ID
"""

import argparse
import random
import sys
from collections.abc import Callable
from math import comb

from evals.dataset import EXPECTED_ACTION, Item
from evals.metrics import average
from evals.record import RUNS_DIR
from evals.report import REPORT_DIR, load_run, show

SEED = 42
RESAMPLES = 10_000
GROUPS: dict[str, Callable[[Item], bool]] = {
    "전체": lambda item: True,
    "되묻기와 거부": lambda item: item.expected_action != "answer",
    "되묻기": lambda item: item.expected_action == "clarify",
    "거부": lambda item: item.expected_action == "insufficient",
    "답하기": lambda item: item.expected_action == "answer",
}

# 유형별 비중. 평가셋의 비율은 실제 질문의 비율이 아니므로, 비율을 바꿔도 결론이 같은지 본다.
WEIGHTINGS: dict[str, dict[str, float]] = {
    "일곱 유형을 같은 비중으로": dict.fromkeys(EXPECTED_ACTION, 1 / 7),
    "세 행동을 같은 비중으로": {kind: 1 / 15 if action == "answer" else 1 / 3 for kind, action in EXPECTED_ACTION.items()},
    "구어체와 모호한 질문을 절반으로": {
        kind: 0.25 if kind in ("colloquial", "ambiguous") else 0.1 for kind in EXPECTED_ACTION
    },
}


# --- 문항별 점수 ---


def action_scores(rows: list[dict]) -> dict[str, float]:
    """여러 번 생성했으면 맞은 비율. 같은 문항의 반복을 따로 세면 표본이 많은 것처럼 보인다."""
    hits: dict[str, list[float]] = {}
    for row in rows:
        if row["answered"]:
            hits.setdefault(row["item"].id, []).append(float(row["action"] == row["item"].expected_action))
    return {item_id: sum(values) / len(values) for item_id, values in hits.items()}


def judged_scores(rows: list[dict], key: str) -> dict[str, float]:
    return {row["item"].id: row[key] for row in rows if row["judged"] and row[key] is not None}


METRICS: dict[str, Callable[[list[dict]], dict[str, float]]] = {
    "행동 정확도": action_scores,
    "수용기준 충족률": lambda rows: judged_scores(rows, "criteria_rate"),
    "근거 충실성": lambda rows: judged_scores(rows, "support_rate"),
}


# --- 통계 ---


def bootstrap_interval(differences: list[float]) -> tuple[float, float] | None:
    """문항을 다시 뽑아 구한 평균 차이의 95% 구간"""
    if not differences:
        return None
    rng = random.Random(SEED)
    size = len(differences)
    means = sorted(sum(rng.choices(differences, k=size)) / size for _ in range(RESAMPLES))
    return means[int(RESAMPLES * 0.025)], means[int(RESAMPLES * 0.975) - 1]


def mcnemar(better: int, worse: int) -> float:
    """차이가 없다면 좋아진 수와 나빠진 수가 반반일 것이라고 보고 구한 양측 p값. 문항이 적어 정확 검정을 쓴다."""
    total = better + worse
    if total == 0:
        return 1.0
    tail = sum(comb(total, count) for count in range(min(better, worse) + 1)) / 2**total
    return min(1.0, 2 * tail)


def compare_scores(before: dict[str, float], after: dict[str, float]) -> dict:
    """양쪽에 모두 점수가 있는 문항만 비교한다."""
    ids = [item_id for item_id in before if item_id in after]
    differences = [after[item_id] - before[item_id] for item_id in ids]
    return {
        "count": len(ids),
        "before": average([before[item_id] for item_id in ids]),
        "after": average([after[item_id] for item_id in ids]),
        "difference": average(differences),
        "interval": bootstrap_interval(differences),
        "better": [item_id for item_id, value in zip(ids, differences) if value > 0],
        "worse": [item_id for item_id, value in zip(ids, differences) if value < 0],
    }


def majority_change(before: dict[str, float], after: dict[str, float]) -> tuple[int, int]:
    """문항마다 다수 결과를 맞음 또는 틀림으로 정하고, (좋아진 수, 나빠진 수)를 센다."""
    pairs = [(before[item_id] > 0.5, after[item_id] > 0.5) for item_id in before if item_id in after]
    return pairs.count((False, True)), pairs.count((True, False))


def weighted_difference(by_type: dict[str, list[float]], weights: dict[str, float]) -> tuple[float, float, float]:
    """유형별 평균 차이를 비중대로 더한 값과 95% 구간. 유형마다 따로 다시 뽑아 비중을 유지한다."""

    def total(groups: dict[str, list[float]]) -> float:
        return sum(weights[kind] * sum(values) / len(values) for kind, values in groups.items())

    rng = random.Random(SEED)
    drawn = sorted(
        total({kind: rng.choices(values, k=len(values)) for kind, values in by_type.items()}) for _ in range(RESAMPLES)
    )
    return total(by_type), drawn[int(RESAMPLES * 0.025)], drawn[int(RESAMPLES * 0.975) - 1]


# --- 리포트 ---


def metric_table(name: str, before: list[dict], after: list[dict]) -> list[str]:
    score = METRICS[name]
    lines = [
        f"## {name}",
        "",
        "| 문항 | 수 | 전 | 후 | 차이 | 95% 구간 | 좋아진 문항 | 나빠진 문항 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group, belongs in GROUPS.items():
        old, new = [score([row for row in rows if belongs(row["item"])]) for rows in (before, after)]
        result = compare_scores(old, new)
        interval = "N/A" if result["interval"] is None else "{:+.3f}~{:+.3f}".format(*result["interval"])
        difference = "N/A" if result["difference"] is None else f"{result['difference']:+.3f}"
        lines.append(
            f"| {group} | {result['count']} | {show(result['before'])} | {show(result['after'])} | {difference} "
            f"| {interval} | {len(result['better'])} | {len(result['worse'])} |"
        )
    total = compare_scores(score(before), score(after))
    better, worse = ", ".join(total["better"]) or "없음", ", ".join(total["worse"]) or "없음"
    return [*lines, "", f"- 좋아진 문항: {better}", f"- 나빠진 문항: {worse}", ""]


def differences_by_type(name: str, before: list[dict], after: list[dict]) -> dict[str, list[float]]:
    old, new = METRICS[name](before), METRICS[name](after)
    types = {row["item"].id: row["item"].type for row in before}
    groups: dict[str, list[float]] = {}
    for item_id in old:
        if item_id in new:
            groups.setdefault(types[item_id], []).append(new[item_id] - old[item_id])
    return groups


def weighting_lines(before: list[dict], after: list[dict]) -> list[str]:
    lines = ["## 유형 비율을 바꿔도 결론이 같은가", "", "| 비중 | 지표 | 차이 | 95% 구간 |", "|---|---|---:|---:|"]
    # 근거 충실성은 answer로 답한 문항에만 있어 유형이 빠지므로 넣지 않는다.
    for name in ("행동 정확도", "수용기준 충족률"):
        by_type = differences_by_type(name, before, after)
        for label, weights in WEIGHTINGS.items():
            if set(by_type) != set(weights):
                lines.append(f"| {label} | {name} | N/A | N/A |")
                continue
            value, low, high = weighted_difference(by_type, weights)
            lines.append(f"| {label} | {name} | {value:+.3f} | {low:+.3f}~{high:+.3f} |")
    return [*lines, ""]


def mcnemar_lines(before: list[dict], after: list[dict]) -> list[str]:
    lines = ["## McNemar 검정 (행동, 문항별 다수 결과)", "", "| 문항 | 좋아짐 | 나빠짐 | p값 |", "|---|---:|---:|---:|"]
    for group, belongs in GROUPS.items():
        old, new = [action_scores([row for row in rows if belongs(row["item"])]) for rows in (before, after)]
        better, worse = majority_change(old, new)
        lines.append(f"| {group} | {better} | {worse} | {mcnemar(better, worse):.3f} |")
    return [*lines, ""]


def condition_line(name: str, meta: dict) -> str:
    settings = meta["settings"]
    return (
        f"- {name}: `{meta['run_id']}` (검색 {settings.get('search', 'v1')}, 프롬프트 {settings['prompt']}, "
        f"{settings['repeat']}회 생성)"
    )


def check_comparable(before: dict, after: dict) -> None:
    """문항이나 모델, Judge 프롬프트가 다르면 무엇 때문에 점수가 달라졌는지 알 수 없다."""
    same_files = [name for name in before["files"] if "judge_" in name or "gold" in name]
    changed = [name for name in same_files if before["files"][name] != after["files"].get(name)]
    changed += [role for role in before["models"] if before["models"][role] != after["models"].get(role)]
    if before["settings"]["split"] != after["settings"]["split"]:
        changed.append("split")
    if changed:
        raise ValueError(f"조건이 달라 비교할 수 없습니다: {', '.join(changed)}")


def write_comparison(before: tuple, after: tuple) -> str:
    (old_meta, _, old_rows), (new_meta, _, new_rows) = before, after
    lines = [
        f"# 전후 비교 ({old_meta['settings']['split']})",
        "",
        condition_line("전", old_meta),
        condition_line("후", new_meta),
        "- 95% 구간이 0을 포함하면 나아졌다고 단정하지 않는다. 여러 번 생성한 행동은 문항별 평균으로 비교한다.",
        "- 근거 충실성은 양쪽 모두 answer로 답한 문항만 비교한다.",
        "",
    ]
    for name in METRICS:
        lines += metric_table(name, old_rows, new_rows)
    return "\n".join([*lines, *mcnemar_lines(old_rows, new_rows), *weighting_lines(old_rows, new_rows)])


def main() -> int:
    parser = argparse.ArgumentParser(description="두 실행의 전후 비교")
    parser.add_argument("--before", metavar="실행ID", required=True)
    parser.add_argument("--after", metavar="실행ID", required=True)
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")
    try:
        before, after = load_run(RUNS_DIR / args.before), load_run(RUNS_DIR / args.after)
        check_comparable(before[0], after[0])
    except (FileNotFoundError, ValueError) as error:
        print("오류:", error)
        return 1
    report = write_comparison(before, after)
    path = REPORT_DIR / f"compare-{args.before}-vs-{args.after}.md"
    path.write_text(report, encoding="utf-8", newline="\n")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
