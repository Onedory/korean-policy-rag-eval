"""새 Test의 초안을 다른 회사의 모델에게 보여 주고, 판단이 갈리는 문항을 찾는다.

python -m evals.label_check    유료 호출 90회

1. 기대 행동: 정답을 숨기고 질문과 문서만 주어 행동을 고르게 한다. (60문항)
2. 수용기준: 답이 있는 문항에서, 기준이 문서와 맞는지 묻는다. (30문항)

모델의 판단이 정답은 아니다. 사람이 검수할 때 더 자세히 볼 문항을 고르는 데만 쓴다.
"""

import sys
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.config import ConfigError, load_compare_config, load_embedding_config, load_env_file
from app.schemas import Action
from evals import record
from evals.dataset import NEW_PATH, Item, load_items, squeeze
from evals.judge import PROMPT_DIR
from evals.judge_check import run_tasks
from evals.report import read_latest
from rag.chunk import Chunk
from rag.llm import LLMClient
from rag.retrieve import Retriever

FOLDER = record.RUNS_DIR / "label-check"
DOCUMENTS = 6


class ActionChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str
    action: Action


class CriterionCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str
    verdict: Literal["예", "아니오"]


class CriteriaCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checks: list[CriterionCheck]


def is_evidence(item: Item, chunk: Chunk) -> bool:
    text = squeeze(chunk.text)
    return any(chunk.doc_id == evidence.doc_id and squeeze(evidence.quote) in text for evidence in item.evidence)


def find_documents(retriever: Retriever, item: Item) -> str:
    """검색 결과에 근거 청크를 더한다. 검색이 놓친 탓에 판단이 갈리는 일을 막는다."""
    found = {hit.chunk.chunk_id for hit in retriever.search(item.question, DOCUMENTS)}
    # 문서 순서로 놓아서 무엇이 근거인지 드러나지 않게 한다.
    return "\n\n".join(c.text for c in retriever.chunks if c.chunk_id in found or is_evidence(item, c))


def ask(client: LLMClient, prompt: str, content: str, schema: type[BaseModel]) -> dict:
    system = (PROMPT_DIR / prompt).read_text(encoding="utf-8")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
    result = client.ask(messages, schema)
    return {**result.parsed.model_dump(), "llm_responses": result.responses}


def make_tasks(client: LLMClient, items: list[Item], documents: dict[str, str]) -> dict:
    tasks = {}
    for item in items:
        content = f"[질문]\n{item.question}\n\n[문서]\n{documents[item.id]}"
        tasks[f"{item.id}-action"] = lambda content=content: ask(client, "check_action.md", content, ActionChoice)
        if item.expected_action == "answer":
            criteria = "\n".join(f"{n}. {criterion.text}" for n, criterion in enumerate(item.criteria, 1))
            content += f"\n\n[채점 기준]\n{criteria}"
            tasks[f"{item.id}-criteria"] = lambda content=content: ask(
                client, "check_criteria.md", content, CriteriaCheck
            )
    return tasks


def find_doubts(item: Item, results: dict) -> list[str]:
    """초안과 모델의 판단이 갈린 점."""
    choice = results[f"{item.id}-action", 1]
    doubts = []
    if choice["action"] != item.expected_action:
        doubts.append(f"행동 {item.expected_action} / 모델 {choice['action']}: {choice['reason']}")
    checks = results.get((f"{item.id}-criteria", 1), {}).get("checks", [])
    if item.expected_action == "answer" and len(checks) != len(item.criteria):
        doubts.append("모델이 기준 수만큼 판정하지 않음")
    doubts += [
        f"기준 '{criterion.text}': {check['reason']}"
        for criterion, check in zip(item.criteria, checks)
        if check["verdict"] == "아니오"
    ]
    return doubts


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    load_env_file()
    try:
        if not (config := load_compare_config("JUDGE")):
            raise ConfigError("COMPARE_JUDGE_BASE_URL과 COMPARE_JUDGE_MODEL이 비어 있습니다.")
        client = LLMClient(config)
        retriever = Retriever.load(load_embedding_config().model)
    except (ConfigError, OSError) as error:
        print("오류:", error)
        return 1
    items = load_items(NEW_PATH)
    FOLDER.mkdir(parents=True, exist_ok=True)
    documents = {item.id: find_documents(retriever, item) for item in items}
    if failed := run_tasks(FOLDER, make_tasks(client, items, documents)):
        print(f"{failed}건이 남았습니다. 같은 명령을 다시 실행하면 이어서 합니다.")
        return 1
    results = read_latest(FOLDER / "verdicts.jsonl")
    doubts = {item.id: found for item in items if (found := find_doubts(item, results))}
    print(f"\n판단이 갈린 문항 {len(doubts)}/{len(items)}개")
    for item in items:
        for doubt in doubts.get(item.id, []):
            print(f"\n{item.id} {item.question}\n  {doubt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
