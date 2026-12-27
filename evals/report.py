"""저장한 실행 기록으로 점수를 계산하고 요약 리포트를 만든다. API는 호출하지 않는다.

python -m evals.report --replay 실행ID    저장한 점수와 다시 계산한 점수가 같은지 확인한다
"""

import argparse
import json
import sys
from pathlib import Path
from statistics import median

from evals.dataset import EXPECTED_ACTION, ORIGINS, Item
from evals.metrics import ACTIONS, action_rate, average, confusion, context_precision, precision, recall, yes_rate
from evals.record import ROOT, RUNS_DIR
from rag.chunk import Chunk

REPORT_DIR = ROOT / "reports"
# 여러 번 생성해도 채점은 첫 번째 답변만 한다. 비용이 크고, 반복은 행동이 흔들리는지 보기 위한 것이다.
JUDGED_REPEAT = 1


# --- 기록 읽기 ---


def read_lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def read_latest(path: Path) -> dict[tuple[str, int], dict]:
    """(문항, 반복 번호)별 마지막 줄만 남긴다. 오류 뒤에 다시 실행하면 새 줄이 뒤에 붙는다."""
    return {(row["id"], row["repeat"]): row for row in read_lines(path)}


def load_run(folder: Path) -> tuple[dict, list[Item], list[dict]]:
    """실행 조건, 문항, 그리고 답변마다 필요한 값을 모은 줄을 돌려준다."""
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    items = [Item.model_validate(row) for row in read_lines(folder / "items.jsonl")]
    chunks = {row["chunk_id"]: Chunk(**row) for row in read_lines(folder / "chunks.jsonl")}
    answers = read_latest(folder / "answers.jsonl")
    judgments = read_latest(folder / "judgments.jsonl")
    relevance = read_latest(folder / "relevance.jsonl")
    rows = [
        make_row(item, repeat, answers.get((item.id, repeat)), judgments.get((item.id, repeat)), chunks)
        | {"relevance": relevance.get((item.id, repeat))}
        for item in items
        for repeat in range(1, meta["settings"]["repeat"] + 1)
    ]
    return meta, items, rows


def cited_texts(response: dict, chunks: dict[str, Chunk]) -> list[str] | None:
    """answer가 아니면 None이다. 되묻거나 거부한 답에는 확인할 사실 주장이 없다."""
    if response["action"] != "answer":
        return None
    ids = dict.fromkeys(citation["chunk_id"] for citation in response["citations"])
    return [chunks[chunk_id].text for chunk_id in ids]


def make_row(item: Item, repeat: int, answer: dict | None, judgment: dict | None, chunks: dict[str, Chunk]) -> dict:
    row = {"item": item, "repeat": repeat, "answered": bool(answer and not answer["error"]), "judged": False}
    if not row["answered"]:
        return row
    response = answer["response"]
    hits = [chunks[hit["chunk_id"]] for hit in answer["hits"]]
    row |= {
        "action": response["action"],
        "message": response["message"],
        "documents": cited_texts(response, chunks),
        "latency_ms": response["meta"]["latency_ms"],
        "replaced": len(answer["rejections"]) == 2,
        "recall": recall(item, hits),
        "context_precision": context_precision(item, hits),
    }
    if judgment and not judgment["error"]:
        claims = judgment["claims"]
        row |= {
            "judged": True,
            "criteria": judgment["criteria"],
            "claims": claims,
            "criteria_rate": yes_rate([c["verdict"] for c in judgment["criteria"]]),
            "support_rate": yes_rate([c["verdict"] for c in claims]) if claims is not None else None,
        }
    return row


# --- 점수 ---


def has_relevance(row: dict) -> bool:
    return bool(row["relevance"] and not row["relevance"]["error"])


def group_by_evidence(rows: list[dict]) -> dict[str, list[dict]]:
    """검색이 근거를 얼마나 찾았는지로 나눈다. 틀린 이유가 검색인지 답변인지 가르기 위한 것이다."""
    known = [row for row in rows if row["answered"] and row["recall"] is not None]
    return {
        "근거를 모두 찾음": [row for row in known if row["recall"] == 1],
        "일부만 찾음": [row for row in known if 0 < row["recall"] < 1],
        "하나도 못 찾음": [row for row in known if row["recall"] == 0],
    }


def summarize(rows: list[dict]) -> dict:
    """행 묶음 하나의 점수. 전체, 유형별, 출처별에 똑같이 쓴다."""
    done = [row for row in rows if row["answered"]]
    judged = [row for row in rows if row["judged"]]
    relevance = [row["relevance"]["verdict"] for row in rows if has_relevance(row)]
    return {
        "count": len(rows),
        "action_accuracy": average([float(row["action"] == row["item"].expected_action) for row in done]),
        "recall": average([row["recall"] for row in done]),
        "context_precision": average([row["context_precision"] for row in done]),
        "criteria_rate": average([row["criteria_rate"] for row in judged]),
        "support_rate": average([row["support_rate"] for row in judged]),
        "relevance_rate": yes_rate(relevance),
        "support_count": sum(row["support_rate"] is not None for row in judged),
    }


def score_actions(rows: list[dict]) -> dict:
    pairs = [(row["item"].expected_action, row["action"]) for row in rows if row["answered"]]
    return {
        "confusion": confusion(pairs),
        "precision": {action: precision(pairs, action) for action in ACTIONS},
        "recall": {action: action_rate(pairs, action, action) for action in ACTIONS},
        "over_refusal": action_rate(pairs, "answer", "insufficient"),
        "over_clarify": action_rate(pairs, "answer", "clarify"),
    }


def build_scores(rows: list[dict]) -> dict:
    done = [row for row in rows if row["answered"]]
    by_type = {kind: summarize([r for r in rows if r["item"].type == kind]) for kind in EXPECTED_ACTION}
    latencies = [row["latency_ms"] for row in done]
    # 새 Test에는 consult가 있고 manual과 document가 없다. 실제로 있는 출처만 적는다.
    origins = [origin for origin in (*ORIGINS, "consult") if any(row["item"].origin == origin for row in rows)]
    return {
        "total": summarize(rows),
        # 문항이 많은 유형이 점수를 좌우하지 않도록, 유형별 점수를 똑같은 비중으로 평균한 값도 본다.
        "type_mean": {
            key: average([score[key] for score in by_type.values()]) for key in ("action_accuracy", "criteria_rate")
        },
        "by_type": by_type,
        "by_origin": {origin: summarize([r for r in rows if r["item"].origin == origin]) for origin in origins},
        "by_evidence": {name: summarize(group) for name, group in group_by_evidence(rows).items()},
        "actions": score_actions(rows),
        "answer_errors": len(rows) - len(done),
        "judge_errors": sum(
            row["answered"] and not (row["judged"] and has_relevance(row))
            for row in rows
            if row["repeat"] == JUDGED_REPEAT
        ),
        "replaced": sum(row["replaced"] for row in done),
        "latency_ms": {"median": median(latencies), "max": max(latencies)} if latencies else None,
    }


# --- 리포트 ---


def show(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.3f}"


def summary_line(name: str, score: dict) -> str:
    keys = ("action_accuracy", "recall", "context_precision", "criteria_rate", "support_rate", "relevance_rate")
    cells = " | ".join(show(score[key]) for key in keys)
    return f"| {name} | {score['count']} | {cells} | {score['support_count']} |"


def summary_table(scores: dict, k: int) -> list[str]:
    return [
        f"| 구분 | 답변 수 | 행동 정확도 | Recall@{k} | Context Precision@{k} "
        "| 수용기준 충족률 | 근거 충실성 | 질문 관련성 | 충실성 대상 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        summary_line("**전체**", scores["total"]),
        *[summary_line(kind, score) for kind, score in scores["by_type"].items()],
        *[summary_line(f"출처: {origin}", score) for origin, score in scores["by_origin"].items()],
    ]


def evidence_table(groups: dict[str, dict]) -> list[str]:
    lines = ["| 검색 결과 | 답변 수 | 행동 정확도 | 수용기준 충족률 |", "|---|---:|---:|---:|"]
    for name, score in groups.items():
        lines.append(f"| {name} | {score['count']} | {show(score['action_accuracy'])} | {show(score['criteria_rate'])} |")
    return lines


def action_table(actions: dict) -> list[str]:
    lines = [f"| 기대 \\ 실제 | {' | '.join(ACTIONS)} | Recall |", "|---|---:|---:|---:|---:|"]
    for expected in ACTIONS:
        counts = " | ".join(str(actions["confusion"][expected][actual]) for actual in ACTIONS)
        lines.append(f"| {expected} | {counts} | {show(actions['recall'][expected])} |")
    precisions = " | ".join(show(actions["precision"][action]) for action in ACTIONS)
    return [*lines, f"| Precision | {precisions} | |"]


def find_failures(row: dict) -> list[str]:
    if not row["answered"]:
        return ["답변 오류"]
    problems = []
    if row["action"] != row["item"].expected_action:
        problems.append(f"행동: {row['item'].expected_action} → {row['action']}")
    if row["judged"]:
        texts = {criterion.id: criterion.text for criterion in row["item"].criteria}
        problems += [f"기준 미충족: {texts[c['id']]}" for c in row["criteria"] if c["verdict"] == "아니오"]
        problems += [f"근거 없는 주장: {c['claim']}" for c in row["claims"] or [] if c["verdict"] == "아니오"]
    if has_relevance(row) and row["relevance"]["verdict"] == "아니오":
        problems.append(f"질문과 맞지 않음: {row['relevance']['reason']}")
    if problems and row["recall"] == 0:
        problems.append("검색이 근거를 하나도 찾지 못함")
    return problems


def failure_lines(rows: list[dict]) -> list[str]:
    lines = []
    for row in rows:
        if problems := find_failures(row):
            item = row["item"]
            lines += [f"### {item.id} ({item.type})", "", f"질문: {item.question}", ""]
            lines += [f"- {problem}" for problem in problems] + [""]
    return lines or ["없음", ""]


def write_report(meta: dict, scores: dict, rows: list[dict]) -> str:
    settings, models, actions = meta["settings"], meta["models"], scores["actions"]
    latency = scores["latency_ms"]
    lines = [
        f"# 평가 결과: {meta['run_id']}",
        "",
        f"- 문항: {settings['split']}, 검색: {settings.get('search', 'v1')}, 프롬프트: {settings['prompt']}, "
        f"반복: {settings['repeat']}회",
        f"- 답변 모델: {models['answer']}, Judge: {models['judge']}, 임베딩: {models['embedding']}",
        f"- 답변 오류 {scores['answer_errors']}건, 채점 오류 {scores['judge_errors']}건. 오류는 점수에서 빠져 있다.",
        f"- 인용 검사에 두 번 걸려 insufficient로 바꾼 답변: {scores['replaced']}건",
        f"- 응답 시간: 중앙값 {latency['median'] / 1000:.1f}초, 최대 {latency['max'] / 1000:.1f}초" if latency else "- 응답 시간: N/A",
        "",
        "실제 서비스의 성능이 아니라 이 평가셋의 점수다. Judge 점수는 사람 채점과의 일치도를 확인하기 전에는 잠정값이다.",
        "",
        "## 요약",
        "",
        *summary_table(scores, settings["top_k"]),
        "",
        f"유형별 점수의 평균: 행동 정확도 {show(scores['type_mean']['action_accuracy'])}, "
        f"수용기준 충족률 {show(scores['type_mean']['criteria_rate'])}",
        "",
        "## 검색이 근거를 찾았는지에 따른 점수",
        "",
        "근거를 찾지 못한 문항은 답변 프롬프트를 고쳐도 나아지기 어렵다.",
        "",
        *evidence_table(scores["by_evidence"]),
        "",
        "## 행동",
        "",
        *action_table(actions),
        "",
        f"- 과잉 거부율(답해야 하는데 거부): {show(actions['over_refusal'])}",
        f"- 과잉 되묻기율(답해야 하는데 되물음): {show(actions['over_clarify'])}",
        "",
        "## 실패한 문항",
        "",
        *failure_lines(rows),
    ]
    return "\n".join(lines)


def to_json(scores: dict) -> str:
    return json.dumps(scores, ensure_ascii=False, indent=2) + "\n"


def finish_run(folder: Path, report_dir: Path = REPORT_DIR) -> Path:
    """점수와 리포트를 저장하고 리포트의 위치를 돌려준다."""
    meta, _, rows = load_run(folder)
    scores = build_scores(rows)
    (folder / "scores.json").write_text(to_json(scores), encoding="utf-8", newline="\n")
    path = report_dir / f"{meta['run_id']}.md"
    path.write_text(write_report(meta, scores, rows), encoding="utf-8", newline="\n")
    return path


def replay(folder: Path) -> bool:
    """저장한 응답으로 다시 계산한 점수가 저장한 점수와 같은지 확인한다."""
    meta, _, rows = load_run(folder)
    scores = build_scores(rows)
    print(write_report(meta, scores, rows))
    return to_json(scores) == (folder / "scores.json").read_text(encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="저장한 실행 기록으로 점수 다시 계산")
    parser.add_argument("--replay", metavar="실행ID", required=True)
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")
    folder = RUNS_DIR / args.replay
    if not (folder / "scores.json").exists():
        print("오류: 끝까지 실행한 기록이 없습니다:", args.replay)
        return 1
    same = replay(folder)
    print("다시 계산한 점수:", "저장한 점수와 같음" if same else "저장한 점수와 다름")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
