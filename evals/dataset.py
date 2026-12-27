"""평가 문항을 읽고 형식을 검사한다.

python -m evals.dataset                    전체 검사
python -m evals.dataset --show dev         읽기 쉽게 출력 (dev, test 또는 문항 ID)
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Literal

from bs4 import BeautifulSoup
from pydantic import BaseModel, ConfigDict, ValidationError

from app.schemas import Action
from rag.chunk import chunk_all
from rag.collect import RAW_DIR, load_sources

GOLD_DIR = Path(__file__).resolve().parents[1] / "data" / "gold"
GOLD_PATH = GOLD_DIR / "gold.jsonl"
# 첫 Test의 답을 읽고 안내문을 고친 뒤, 그 안내문을 확인하려고 새로 만든 문항이다.
NEW_PATH = GOLD_DIR / "test2.jsonl"

EXPECTED_ACTION: dict[str, Action] = {
    "fact": "answer",
    "reasoning": "answer",
    "summary": "answer",
    "colloquial": "answer",
    "false_premise": "answer",
    "ambiguous": "clarify",
    "unanswerable": "insufficient",
}
ORIGINS = ("manual", "document", "synthetic")
# 유형별 문항 수. 괄호 안은 ORIGINS 순서(사람, 문서 기반, 합성)다.
# 모호하거나 답이 없는 질문은 문서에서 뽑을 수 없으므로 문서 기반이 0개다.
PLAN = {
    "dev": {
        "fact": (1, 2, 0),
        "reasoning": (2, 3, 1),
        "summary": (1, 1, 1),
        "colloquial": (4, 0, 1),
        "false_premise": (1, 2, 0),
        "ambiguous": (3, 0, 2),
        "unanswerable": (3, 0, 2),
    },
    "test": {
        "fact": (2, 4, 2),
        "reasoning": (4, 7, 3),
        "summary": (2, 3, 3),
        "colloquial": (7, 1, 1),
        "false_premise": (3, 2, 0),
        "ambiguous": (9, 0, 4),
        "unanswerable": (8, 0, 5),
    },
}
QUOTA = {
    (split, kind, origin): count
    for split, kinds in PLAN.items()
    for kind, counts in kinds.items()
    for origin, count in zip(ORIGINS, counts)
}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Evidence(StrictModel):
    doc_id: str
    quote: str


class Criterion(StrictModel):
    id: str
    text: str


class Item(StrictModel):
    id: str
    split: Literal["dev", "test", "test2"]
    type: str
    question: str
    expected_action: Action
    evidence: list[Evidence]
    criteria: list[Criterion]
    # manual: 사람이 문서를 보지 않고 쓴 질문
    # document: 원문을 먼저 읽고 만든 질문, 또는 원문에 실린 공식 Q&A
    # synthetic: LLM이 상황을 상상해 만든 질문
    # consult: 공개된 상담 질문의 상황만 참고해 새로 쓴 질문
    origin: Literal["manual", "document", "synthetic", "consult"]
    author: str  # 본인, 지인1, GPT, Claude, 고용24 Q&A 등
    reviewed: bool


def load_items(path: Path) -> list[Item]:
    items = []
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if line.strip():
            try:
                items.append(Item.model_validate_json(line))
            except ValidationError as error:
                raise ValueError(f"{path.name} {number}번째 줄의 형식이 틀렸습니다.\n{error}") from None
    return items


def gold_files(split: str) -> list[Path]:
    """그 구분을 평가할 때 필요한 문항 파일. all은 만든 문항 전체다."""
    if split == "all":
        return [path for path in (GOLD_PATH, NEW_PATH) if path.exists()]
    return [NEW_PATH if split == "test2" else GOLD_PATH]


# --- 인용문 확인 ---


def squeeze(text: str) -> str:
    """공백과, 표를 글로 바꿀 때 넣은 칸 구분 기호를 뺀다."""
    return re.sub(r"[\s|]+", "", text)


class Corpus:
    """근거 인용문이 원문과 청크에 실제로 있는지 확인한다."""

    def __init__(self):
        rows = load_sources()
        self.topic_docs = {row["doc_id"] for row in rows if row["topic"] == "실업급여"}
        self._raw = {row["doc_id"]: self._read_raw(row["doc_id"]) for row in rows}
        self._chunks = [(chunk.doc_id, squeeze(chunk.text)) for chunk in chunk_all(rows)]

    @staticmethod
    def _read_raw(doc_id: str) -> str:
        soup = BeautifulSoup((RAW_DIR / f"{doc_id}.html").read_bytes(), "html.parser")
        for button in soup.select("a.btrCard"):
            button.decompose()
        return squeeze(soup.get_text())

    def find_problem(self, evidence: Evidence) -> str | None:
        quote = squeeze(evidence.quote)
        if evidence.doc_id not in self._raw:
            return f"없는 문서입니다: {evidence.doc_id}"
        if not quote or quote not in self._raw[evidence.doc_id]:
            return f"원문에 없는 인용문입니다: {evidence.quote[:40]}"
        # 청크 경계에서 잘린 인용문은 검색이 완벽해도 Recall에서 틀린 것이 되므로 막는다.
        if not any(doc_id == evidence.doc_id and quote in text for doc_id, text in self._chunks):
            return f"한 청크 안에 들어 있지 않은 인용문입니다: {evidence.quote[:40]}"
        return None


# --- 검사 ---


def check_item(item: Item, corpus: Corpus) -> list[str]:
    problems = []
    if not item.question.strip():
        problems.append("질문이 비어 있습니다.")
    if not item.author.strip():
        problems.append("작성자가 비어 있습니다.")
    if item.type not in EXPECTED_ACTION:
        problems.append(f"없는 유형입니다: {item.type}")
    elif item.expected_action != EXPECTED_ACTION[item.type]:
        problems.append(f"{item.type}의 기대 행동은 {EXPECTED_ACTION[item.type]}입니다.")
    if (item.expected_action == "answer") != bool(item.evidence):
        problems.append("근거는 answer 문항에만, 1개 이상 있어야 합니다.")
    problems += filter(None, map(corpus.find_problem, item.evidence))
    return problems + check_criteria(item)


def check_criteria(item: Item) -> list[str]:
    problems = []
    if not 2 <= len(item.criteria) <= 4:
        problems.append(f"수용기준은 2~4개여야 합니다. 현재 {len(item.criteria)}개입니다.")
    if [criterion.id for criterion in item.criteria] != [f"{item.id}-C{n + 1}" for n in range(len(item.criteria))]:
        problems.append(f"수용기준 ID는 {item.id}-C1부터 차례로 써야 합니다.")
    if any(not criterion.text.strip() for criterion in item.criteria):
        problems.append("빈 수용기준이 있습니다.")
    # 행동 정확도는 answer인지만 본다. 틀린 전제를 바로잡았는지는 수용기준으로 확인해야 한다.
    if item.type == "false_premise" and not any("바로잡는다" in criterion.text for criterion in item.criteria):
        problems.append("잘못된 전제 문항에는 전제를 바로잡는다는 기준이 필요합니다.")
    # 챗봇은 한 번에 두 가지까지만 묻는다. 기준이 더 많이 물으라고 하면 어떤 답도 만점을 받을 수 없다.
    if sum("묻는다" in criterion.text for criterion in item.criteria) > 2:
        problems.append("되묻는 기준은 2개까지만 쓸 수 있습니다.")
    return problems


def check_duplicates(items: list[Item]) -> list[str]:
    """글자가 같은 질문만 찾는다. 표현만 바꾼 질문은 사람이 검수에서 걸러야 한다."""
    problems = []
    for name, values in {
        "ID": [item.id for item in items],
        "질문": [squeeze(item.question) for item in items],
    }.items():
        problems += [f"중복된 {name}: {value}" for value, count in Counter(values).items() if count > 1]
    return problems


def check_counts(items: list[Item]) -> list[str]:
    counts = Counter((item.split, item.type, item.origin) for item in items)
    return [
        f"{split} {kind} {origin}: {counts[split, kind, origin]}/{expected}개"
        for (split, kind, origin), expected in QUOTA.items()
        if counts[split, kind, origin] != expected
    ]


def check_coverage(items: list[Item], corpus: Corpus) -> list[str]:
    """실업급여 문서 22개를 문서 기반 문항이 한 번 이상 다루는지 본다."""
    used = {evidence.doc_id for item in items if item.origin == "document" for evidence in item.evidence}
    return sorted(corpus.topic_docs - used)


def check_all(items: list[Item], corpus: Corpus) -> dict[str, list[str]]:
    errors = [f"{item.id}: {problem}" for item in items for problem in check_item(item, corpus)]
    return {
        "고칠 것": errors + check_duplicates(items),
        "개수가 다른 칸": check_counts(items),
        "다루지 않은 문서": check_coverage(items, corpus),
        "검수 전 문항": [item.id for item in items if not item.reviewed],
    }


def check_new(items: list[Item], old: list[Item], corpus: Corpus) -> dict[str, list[str]]:
    """새 Test는 출처별 개수를 정하지 않았다. 대신 옛 문항과 겹치지 않는지 본다."""
    errors = [f"{item.id}: {problem}" for item in items for problem in check_item(item, corpus)]
    errors += [f"{item.id}: split은 test2여야 합니다." for item in items if item.split != "test2"]
    return {
        "고칠 것": errors + check_duplicates(old + items),
        "검수 전 문항": [item.id for item in items if not item.reviewed],
    }


# --- 출력 ---


def show(items: list[Item], target: str) -> None:
    for item in items:
        if target not in (item.split, item.id):
            continue
        print(f"\n{item.id} [{item.type} → {item.expected_action}] {item.origin}/{item.author} {'검수함' if item.reviewed else '초안'}")
        print("  질문:", item.question)
        for evidence in item.evidence:
            print(f"  근거: {evidence.doc_id}  {evidence.quote}")
        for criterion in item.criteria:
            print(f"  기준: {criterion.text}")


def main() -> int:
    parser = argparse.ArgumentParser(description="평가 문항 검사")
    parser.add_argument("--show", metavar="대상", help="dev, test, test2 또는 문항 ID")
    parser.add_argument("--new", action="store_true", help="새 Test(test2.jsonl)를 검사한다")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")
    try:
        old, new = load_items(GOLD_PATH), load_items(NEW_PATH) if NEW_PATH.exists() else []
    except ValueError as error:
        print("오류:", error)
        return 1
    if args.show:
        show(old + new, args.show)
        return 0

    if args.new:
        results = check_new(new, old, Corpus())
        print(f"새 Test {len(new)}개", dict(Counter(item.type for item in new)))
    else:
        results = check_all(old, Corpus())
        print(f"Gold Set {len(old)}/{sum(QUOTA.values())}개")
    for name, problems in results.items():
        print(f"\n[{name}] {len(problems)}건")
        separator = ", " if name == "검수 전 문항" else "\n  "
        if problems:
            print("  " + separator.join(problems))
    done = not any(results.values())
    print("\n결과:", "검사 통과" if done else "아직 고정할 수 없음")
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
