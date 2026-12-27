"""답변 생성, 채점, 요약 리포트를 명령 하나로 실행한다.

python -m evals.run --split dev --search v1 --prompt v1
python -m evals.run --resume 실행ID          끊긴 곳부터 이어서 실행한다. 끝난 문항은 다시 부르지 않는다
"""

import argparse
import json
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from app.config import ConfigError, load_embedding_config, load_env_file, load_model_config
from evals import record
from evals.dataset import Item, gold_files, load_items
from evals.freeze import check_frozen, frozen_path
from evals.judge import CLAIMS_PROMPT, CRITERION_PROMPT, RELEVANCE_PROMPT, Judge
from evals.report import JUDGED_REPEAT, cited_texts, finish_run, read_latest, read_lines
from rag.chunk import Chunk
from rag.collect import SOURCES
from rag.generate import PROMPT_DIR, SEARCH_TOP_K, Answerer, AnswerResult, make_retriever
from rag.llm import LLMClient, LLMError
from rag.retrieve import Retriever

# Key나 주소가 틀리면 나머지 문항도 모두 실패하므로 바로 멈춘다.
FATAL_STATUS = (401, 403, 404)
# 동시에 처리하는 문항 수
WORKERS = 4


# --- 준비 ---


def select_items(items: list[Item], split: str) -> list[Item]:
    chosen = [item for item in items if split in (item.split, "all")]
    if waiting := [item.id for item in chosen if not item.reviewed]:
        raise ValueError(f"검수하지 않은 문항이 있습니다: {', '.join(waiting)}")
    return chosen


def make_meta(settings: dict, answer_model: str, judge_model: str, index_meta: dict) -> dict:
    judge_prompts = [CRITERION_PROMPT, CLAIMS_PROMPT, RELEVANCE_PROMPT]
    search_prompts = [PROMPT_DIR / "search_toc.md"] if settings["search"] == "v2" else []
    files = [*gold_files(settings["split"]), SOURCES, PROMPT_DIR / f"answer_{settings['prompt']}.md", *search_prompts, *judge_prompts]
    meta = record.conditions(f"{settings['split']}-search_{settings['search']}-prompt_{settings['prompt']}", files)
    # 응답에 적힌 실제 모델 ID는 문항마다 원본 응답에 남는다.
    meta["models"] = {
        "answer": answer_model,
        "judge": judge_model,
        "embedding": index_meta["model"],
        "embedding_revision": index_meta["revision"],
    }
    # temperature, seed, 추론 강도는 지원을 확인하지 못해 보내지 않았다는 뜻으로 null을 적는다.
    fixed = {"temperature": None, "seed": None, "reasoning_effort": None}
    meta["settings"] = {**settings, "top_k": SEARCH_TOP_K[settings["search"]], **fixed}
    return meta


def start_run(meta: dict, items: list[Item], base: Path) -> Path:
    folder = base / meta["run_id"]
    folder.mkdir(parents=True)
    write_meta(folder, meta)
    for item in items:
        append(folder / "items.jsonl", item.model_dump())
    return folder


def write_meta(folder: Path, meta: dict) -> None:
    text = json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    (folder / "run.json").write_text(text, encoding="utf-8", newline="\n")


def check_same_conditions(old: dict, new: dict) -> None:
    """조건이 바뀐 채로 이어서 실행하면 한 점수 안에 서로 다른 실험이 섞인다."""
    changed = [key for key in ("models", "settings", "packages") if old[key] != new[key]]
    # 나중에 새 지표의 프롬프트가 늘어난 것은 괜찮다. 이미 쓴 파일이 바뀐 것만 막는다.
    changed += [path for path, value in old["files"].items() if new["files"].get(path) != value]
    if changed:
        raise ValueError(f"처음 실행한 때와 조건이 달라 이어서 실행할 수 없습니다: {', '.join(changed)}")


def append(path: Path, row: dict) -> None:
    # 한 문항이 끝날 때마다 바로 저장해야 중간에 끊겨도 이어서 할 수 있다.
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


def finished(path: Path) -> set[tuple[str, int]]:
    """오류 없이 끝난 (문항, 반복 번호). 오류가 난 문항은 이어서 실행할 때 다시 한다."""
    return {key for key, row in read_latest(path).items() if not row["error"]}


# --- 실행 ---


def work_together(todo: list, work: Callable) -> Iterator[tuple]:
    """여러 건을 동시에 하고 (할 일, 결과)를 처음 순서대로 돌려준다."""
    # 첫 건은 혼자 한다. Key가 틀렸으면 나머지를 부르기 전에 여기서 멈춘다.
    for task in todo[:1]:
        yield task, work(task)
    with ThreadPoolExecutor(WORKERS) as pool:
        try:
            yield from zip(todo[1:], pool.map(work, todo[1:]))
        finally:
            pool.shutdown(cancel_futures=True)


def run_answers(folder: Path, items: list[Item], repeat: int, answerer: Answerer) -> None:
    path = folder / "answers.jsonl"
    done = finished(path)
    saved_chunks = {row["chunk_id"] for row in read_lines(folder / "chunks.jsonl")}
    todo = [(item, number) for number in range(1, repeat + 1) for item in items if (item.id, number) not in done]

    def answer(task: tuple[Item, int]) -> AnswerResult | LLMError:
        try:
            return answerer.answer(task[0].question)
        except LLMError as error:
            if error.status in FATAL_STATUS:
                raise
            return error

    for count, ((item, number), result) in enumerate(work_together(todo, answer), 1):
        row = {"id": item.id, "repeat": number, "error": None}
        if isinstance(result, LLMError):
            append(path, row | {"error": str(result)})
            print(f"  답변 {count}/{len(todo)} {item.id} 오류: {result}")
            continue
        for hit in result.hits:
            # 청크 글은 한 번만 저장한다. 이것이 있어야 색인 없이도 점수를 다시 계산할 수 있다.
            if hit.chunk.chunk_id not in saved_chunks:
                append(folder / "chunks.jsonl", asdict(hit.chunk))
                saved_chunks.add(hit.chunk.chunk_id)
        row |= {
            "response": result.response.model_dump(),
            "hits": [{"chunk_id": hit.chunk.chunk_id, "score": round(hit.score, 6)} for hit in result.hits],
            "rejections": result.rejections,
            "llm_responses": result.llm_responses,
            "search_responses": result.search_responses,
        }
        append(path, row)
        print(f"  답변 {count}/{len(todo)} {item.id} {item.expected_action} → {result.response.action}")


def run_judgments(folder: Path, items: list[Item], judge: Judge) -> None:
    chunks = {row["chunk_id"]: Chunk(**row) for row in read_lines(folder / "chunks.jsonl")}

    def judge_answer(item: Item, response: dict) -> dict:
        return judge.judge(item, response["message"], cited_texts(response, chunks))

    def judge_relevance(item: Item, response: dict) -> dict:
        return judge.judge_relevance(item.question, response["message"])

    run_judge_step(folder, items, "judgments", "채점", judge_answer)
    run_judge_step(folder, items, "relevance", "관련성", judge_relevance)


def run_judge_step(
    folder: Path, items: list[Item], name: str, label: str, judge_one: Callable[[Item, dict], dict]
) -> None:
    """저장한 답변을 하나씩 채점한다. 지표마다 파일이 달라, 지표를 추가해도 앞의 채점을 다시 하지 않는다."""
    path = folder / f"{name}.jsonl"
    done = finished(path)
    answers = read_latest(folder / "answers.jsonl")
    keys = [(item, (item.id, JUDGED_REPEAT)) for item in items]
    todo = [(item, answers[key]) for item, key in keys if key not in done and not answers[key]["error"]]

    def judge(task: tuple[Item, dict]) -> dict:
        try:
            return {"error": None, **judge_one(task[0], task[1]["response"])}
        except LLMError as error:
            if error.status in FATAL_STATUS:
                raise
            return {"error": str(error)}

    for count, ((item, _), result) in enumerate(work_together(todo, judge), 1):
        append(path, {"id": item.id, "repeat": JUDGED_REPEAT, **result})
        print(f"  {label} {count}/{len(todo)} {item.id}" + (f" 오류: {result['error']}" if result["error"] else ""))


def show_expected_calls(items: list[Item], repeat: int, search: str) -> None:
    # 검색 v2는 목차에서 절을 고르느라 답변마다 한 번 더 부른다.
    answers = len(items) * repeat * (2 if search == "v2" else 1)
    # 기준마다 1회, 관련성은 답변마다 1회, 근거 충실성은 answer로 답한 것마다 1회다.
    least = sum(len(item.criteria) for item in items) + len(items)
    print(f"예상 유료 호출: 검색과 답변 {answers}회, 채점 {least}~{least + len(items)}회 (형식 오류로 다시 부르면 늘어남)")


def resume_command(run_id: str) -> str:
    """그대로 복사해 쓸 수 있게, 지금 실행 중인 가상환경의 파이썬 경로를 넣는다."""
    python = Path(sys.executable)
    name = python.relative_to(record.ROOT) if python.is_relative_to(record.ROOT) else "python"
    return f"{name} -m evals.run --resume {run_id}"


# --- 명령 ---


def execute(args: argparse.Namespace) -> Path:
    settings = {"split": args.split, "search": args.search, "prompt": args.prompt, "repeat": args.repeat}
    old = None
    if args.resume:
        folder = record.RUNS_DIR / args.resume
        old = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        settings = {key: old["settings"].get(key, value) for key, value in settings.items()}

    items = [item for path in gold_files(settings["split"]) for item in load_items(path)]
    items = select_items(items, settings["split"])
    answer_config, judge_config = load_model_config("ANSWER"), load_model_config("JUDGE")
    retriever = Retriever.load(load_embedding_config().model)
    meta = make_meta(settings, answer_config.model, judge_config.model, retriever.meta)
    if settings["split"] != "dev":
        check_frozen(meta, frozen_path(settings["split"]))
    if old:
        check_same_conditions(old, meta)
        write_meta(folder, old | {"files": meta["files"]})
    else:
        folder = start_run(meta, items, record.RUNS_DIR)
        show_expected_calls(items, settings["repeat"], settings["search"])

    print("실행 ID:", folder.name)
    try:
        client = LLMClient(answer_config)
        searcher = make_retriever(settings["search"], retriever, client)
        run_answers(folder, items, settings["repeat"], Answerer(searcher, client, settings["prompt"]))
        run_judgments(folder, items, Judge(LLMClient(judge_config)))
    except (KeyboardInterrupt, LLMError):
        print("\n중단됐습니다. 이어서 하려면:", resume_command(folder.name))
        raise
    return finish_run(folder)


def main() -> int:
    parser = argparse.ArgumentParser(description="평가 실행")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--split", choices=["dev", "test", "test2", "all"])
    target.add_argument("--resume", metavar="실행ID")
    parser.add_argument("--search", choices=list(SEARCH_TOP_K), default="v1", help="v1: 임베딩, v2: 목차")
    parser.add_argument("--prompt", default="v1", help="answer_<이름>.md의 이름")
    parser.add_argument("--repeat", type=int, default=1, help="문항마다 답변을 만드는 횟수")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")
    load_env_file()
    try:
        path = execute(args)
    except (ConfigError, FileNotFoundError, ValueError, LLMError) as error:
        print("오류:", error)
        return 1
    except KeyboardInterrupt:
        return 1
    print("\n" + path.read_text(encoding="utf-8").split("## 실패한 문항")[0])
    print("전체 리포트:", path.relative_to(record.ROOT).as_posix())
    scores = json.loads((record.RUNS_DIR / path.stem / "scores.json").read_text(encoding="utf-8"))
    if scores["answer_errors"] or scores["judge_errors"]:
        print("오류로 빠진 문항이 있습니다. 마저 하려면:", resume_command(path.stem))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
