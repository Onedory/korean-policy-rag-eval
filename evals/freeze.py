"""Test를 실행하기 전에 평가 조건을 고정한다.

python -m evals.freeze --split test2

Test를 본 뒤에 문항이나 프롬프트를 고치면 점수를 믿을 수 없다. 그래서 파일의 해시와 모델 이름을 저장해 두고,
하나라도 달라지면 Test 실행을 거부한다.
"""

import argparse
import json
import sys
from pathlib import Path

from app.config import ConfigError, load_embedding_config, load_env_file, load_model_config
from evals import record
from evals.dataset import NEW_PATH, gold_files, load_items
from evals.judge import CLAIMS_PROMPT, CRITERION_PROMPT, RELEVANCE_PROMPT
from rag.collect import SOURCES
from rag.generate import PROMPT_DIR
from rag.retrieve import Retriever

FROZEN_PATH = record.ROOT / "evals" / "FROZEN.json"
# 새 Test를 위한 고정. 전체(all)를 평가할 때도 이것을 쓴다.
NEW_FROZEN_PATH = record.ROOT / "evals" / "FROZEN2.json"


def frozen_path(split: str) -> Path:
    return FROZEN_PATH if split == "test" else NEW_FROZEN_PATH


def frozen_files(path: Path = FROZEN_PATH) -> list[Path]:
    answer_prompts = sorted(PROMPT_DIR.glob("answer_*.md"))
    judge_prompts = [CRITERION_PROMPT, CLAIMS_PROMPT, RELEVANCE_PROMPT]
    gold = gold_files("all") if path == NEW_FROZEN_PATH else gold_files("test")
    return [*gold, SOURCES, *answer_prompts, PROMPT_DIR / "search_toc.md", *judge_prompts]


def freeze(models: dict, path: Path = FROZEN_PATH) -> dict:
    if path.exists():
        raise ValueError(f"이미 고정했습니다: {path.name}")
    files = frozen_files(path)
    items = [item for file in files if file.suffix == ".jsonl" for item in load_items(file)]
    if waiting := [item.id for item in items if not item.reviewed]:
        raise ValueError(f"검수하지 않은 문항이 있습니다: {', '.join(waiting)}")
    conditions = record.conditions("frozen", files)
    frozen = {
        "frozen_at": conditions["started_at"],
        "git_commit": conditions["git_commit"],
        "models": models,
        "files": conditions["files"],
    }
    path.write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return frozen


def check_frozen(meta: dict, path: Path = FROZEN_PATH) -> None:
    """실행하려는 조건이 고정한 조건과 같은지 확인한다."""
    if not path.exists():
        raise ValueError("아직 고정하지 않아 Test를 실행할 수 없습니다. evals.freeze로 고정한 뒤에 실행합니다.")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    changed = [name for name, value in meta["files"].items() if frozen["files"].get(name) != value]
    changed += [role for role, name in meta["models"].items() if frozen["models"].get(role) != name]
    if changed:
        raise ValueError(f"고정한 뒤에 바뀌어 Test를 실행할 수 없습니다: {', '.join(changed)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="평가 조건 고정")
    parser.add_argument("--split", choices=["test", "test2"], required=True)
    path = frozen_path(parser.parse_args().split)
    sys.stdout.reconfigure(errors="replace")
    load_env_file()
    try:
        index_meta = Retriever.load(load_embedding_config().model).meta
        models = {
            "answer": load_model_config("ANSWER").model,
            "judge": load_model_config("JUDGE").model,
            "embedding": index_meta["model"],
            "embedding_revision": index_meta["revision"],
        }
        if path == NEW_FROZEN_PATH and not NEW_PATH.exists():
            raise ValueError(f"새 Test 파일이 없습니다: {NEW_PATH.name}")
        frozen = freeze(models, path)
    except (ConfigError, FileNotFoundError, ValueError) as error:
        print("오류:", error)
        return 1
    print(f"파일 {len(frozen['files'])}개와 모델을 고정했습니다: {path.relative_to(record.ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
