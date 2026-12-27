"""가짜 답변기와 Judge로 실행, 이어 하기, 리포트, 재계산을 확인한다. 실제 API는 호출하지 않는다."""

import json

import pytest

from app.schemas import AskResponse, Citation, Meta
from evals import human as h
from evals import report as rp
from evals import run as r
from evals.dataset import Item
from rag.chunk import Chunk
from rag.generate import AnswerResult
from rag.llm import LLMError
from rag.retrieve import Hit

CHUNK = Chunk("d#01", "d", "이주비", "신청", "이주비 > 신청\n14일 이내에 제출", "u", "2026-11-30")
INDEX_META = {"model": "emb", "revision": "abc"}


def make_item(number, kind="fact", action="answer", **values):
    item = {
        "id": f"G{number:03d}",
        "split": "dev",
        "type": kind,
        "question": f"질문 {number}",
        "expected_action": action,
        "evidence": [{"doc_id": "d", "quote": "14일 이내에"}] if action == "answer" else [],
        "criteria": [{"id": f"G{number:03d}-C{n}", "text": f"기준 {n}"} for n in (1, 2)],
        "origin": "manual",
        "author": "본인",
        "reviewed": True,
    }
    return Item.model_validate({**item, **values})


ITEMS = [make_item(1), make_item(2), make_item(3, "ambiguous", "clarify")]


class FakeAnswerer:
    """질문마다 정한 행동으로 답한다. 값이 예외면 던진다."""

    def __init__(self, **actions):
        self.actions = {"질문 1": "answer", "질문 2": "insufficient", "질문 3": "clarify"}
        self.actions |= {f"질문 {key[1:]}": value for key, value in actions.items()}
        self.asked = []

    def answer(self, question):
        self.asked.append(question)
        action = self.actions[question]
        if isinstance(action, Exception):
            raise action
        citations = [Citation(chunk_id="d#01", title="", section="", url="", quote="14일")] if action == "answer" else []
        response = AskResponse(
            action=action,
            message=f"{question}의 답",
            missing_info=[],
            citations=citations,
            as_of="2026-11-30",
            disclaimer="",
            meta=Meta(model="served", prompt_version="v1", latency_ms=2000),
        )
        return AnswerResult(response, [Hit(CHUNK, 0.5)], [{"model": "served"}], [])


class FakeJudge:
    """첫 기준은 예, 둘째 기준은 아니오. 주장은 둘 중 하나만 근거가 있다."""

    def __init__(self, error=None):
        self.error = error
        self.calls = []
        self.relevance_calls = []

    def judge(self, item, message, cited):
        self.calls.append((item.id, cited))
        if self.error:
            raise self.error
        verdicts = zip(item.criteria, ("예", "아니오"))
        claims = [{"claim": f"주장 {v}", "evidence": "", "verdict": v} for v in ("예", "아니오")]
        return {
            "criteria": [{"id": c.id, "quote": "", "reason": "", "verdict": v} for c, v in verdicts],
            "claims": claims if cited else None,
            "llm_responses": [],
        }

    def judge_relevance(self, question, message):
        """질문 2의 답만 질문과 맞지 않는다고 본다."""
        if self.error:
            raise self.error
        self.relevance_calls.append(question)
        verdict = "아니오" if question == "질문 2" else "예"
        return {"quote": "", "reason": "딴소리", "verdict": verdict, "llm_responses": []}


@pytest.fixture(autouse=True)
def one_at_a_time(monkeypatch):
    """부른 순서를 확인하려고 하나씩 처리한다."""
    monkeypatch.setattr(r, "WORKERS", 1)


def test_working_together_keeps_order(monkeypatch):
    monkeypatch.setattr(r, "WORKERS", 4)
    assert list(r.work_together([3, 1, 2], lambda n: n * 10)) == [(3, 30), (1, 10), (2, 20)]
    assert list(r.work_together([], lambda n: n)) == []


@pytest.fixture
def folder(tmp_path):
    meta = r.make_meta({"split": "dev", "search": "v1", "prompt": "v1", "repeat": 1}, "ans", "jud", INDEX_META)
    return r.start_run(meta, ITEMS, tmp_path / "runs")


def execute(folder, answerer=None, judge=None, repeat=1):
    answerer, judge = answerer or FakeAnswerer(), judge or FakeJudge()
    r.run_answers(folder, ITEMS, repeat, answerer)
    r.run_judgments(folder, ITEMS, judge)
    return answerer, judge


def scores_of(folder):
    return rp.build_scores(rp.load_run(folder)[2])


def test_scores_match_hand_calculation(folder):
    execute(folder)
    scores = scores_of(folder)
    assert scores["total"]["action_accuracy"] == pytest.approx(2 / 3)
    assert scores["total"]["recall"] == 1.0  # 근거가 있는 두 문항만
    assert scores["total"]["criteria_rate"] == 0.5
    assert (scores["total"]["support_rate"], scores["total"]["support_count"]) == (0.5, 1)  # answer로 답한 1개만
    assert scores["total"]["context_precision"] == 1.0
    assert scores["total"]["relevance_rate"] == pytest.approx(2 / 3)
    assert scores["actions"]["over_refusal"] == 0.5
    assert scores["type_mean"]["action_accuracy"] == pytest.approx((0.5 + 1.0) / 2)
    assert scores["by_type"]["summary"]["action_accuracy"] is None
    assert (scores["answer_errors"], scores["judge_errors"]) == (0, 0)


def test_only_answers_are_checked_against_cited_documents(folder):
    _, judge = execute(folder)
    assert judge.calls == [("G001", [CHUNK.text]), ("G002", None), ("G003", None)]


def test_resume_calls_only_what_is_left(folder):
    execute(folder, FakeAnswerer(q2=LLMError("HTTP 500", 500)))
    assert scores_of(folder)["answer_errors"] == 1

    answerer, judge = execute(folder)
    assert answerer.asked == ["질문 2"]
    assert [item_id for item_id, _ in judge.calls] == ["G002"]
    assert scores_of(folder)["answer_errors"] == 0

    answerer, judge = execute(folder)
    assert answerer.asked == judge.calls == judge.relevance_calls == []


def test_new_metric_reuses_old_answers_and_judgments(folder):
    """관련성 지표가 없던 때의 기록에는 관련성만 새로 채점한다."""
    execute(folder)
    (folder / "relevance.jsonl").unlink()
    assert scores_of(folder)["total"]["relevance_rate"] is None
    answerer, judge = execute(folder)
    assert answerer.asked == judge.calls == []
    assert len(judge.relevance_calls) == 3


def test_scores_are_split_by_retrieval_result(folder):
    execute(folder)
    rows = rp.load_run(folder)[2]
    rows[1]["recall"] = 0.0
    groups = rp.build_scores(rows)["by_evidence"]
    assert [group["count"] for group in groups.values()] == [1, 0, 1]  # 근거가 없는 ambiguous는 빠진다
    assert groups["근거를 모두 찾음"]["action_accuracy"] == 1.0
    assert groups["하나도 못 찾음"]["action_accuracy"] == 0.0
    assert "검색이 근거를 하나도 찾지 못함" in rp.find_failures(rows[1])


def test_judge_error_is_counted_and_retried(folder):
    execute(folder, judge=FakeJudge(LLMError("시간 초과")))
    assert scores_of(folder)["judge_errors"] == 3
    assert scores_of(folder)["total"]["criteria_rate"] is None
    execute(folder)
    assert scores_of(folder)["judge_errors"] == 0


def test_wrong_key_stops_immediately(folder):
    answerer = FakeAnswerer(q1=LLMError("HTTP 401", 401))
    with pytest.raises(LLMError):
        r.run_answers(folder, ITEMS, 1, answerer)
    assert answerer.asked == ["질문 1"]


def test_repeats_are_answered_but_judged_once(tmp_path):
    meta = r.make_meta({"split": "dev", "search": "v1", "prompt": "v1", "repeat": 3}, "ans", "jud", INDEX_META)
    folder = r.start_run(meta, ITEMS, tmp_path)
    answerer, judge = execute(folder, repeat=3)
    assert (len(answerer.asked), len(judge.calls)) == (9, 3)
    scores = scores_of(folder)
    assert (scores["total"]["count"], scores["judge_errors"]) == (9, 0)


def test_split_selection_needs_reviewed_items():
    items = [make_item(1), make_item(2, split="test")]
    assert [item.id for item in r.select_items(items, "test")] == ["G002"]
    assert len(r.select_items(items, "all")) == 2
    with pytest.raises(ValueError, match="G001"):
        r.select_items([make_item(1, reviewed=False)], "dev")


def test_search_version_is_recorded():
    settings = {"split": "dev", "search": "v2", "prompt": "v1", "repeat": 1}
    meta = r.make_meta(settings, "ans", "jud", INDEX_META)
    assert meta["settings"]["top_k"] == 10 and "prompts/search_toc.md" in meta["files"]
    assert "search_v2" in meta["run_id"]
    old = r.make_meta({**settings, "search": "v1"}, "ans", "jud", INDEX_META)
    assert old["settings"]["top_k"] == 5 and "prompts/search_toc.md" not in old["files"]


def test_resume_is_refused_when_conditions_change():
    settings = {"split": "dev", "search": "v1", "prompt": "v1", "repeat": 1}
    old = r.make_meta(settings, "ans", "jud", INDEX_META)
    r.check_same_conditions(old, r.make_meta(settings, "ans", "jud", INDEX_META))
    with pytest.raises(ValueError, match="models"):
        r.check_same_conditions(old, r.make_meta(settings, "다른 모델", "jud", INDEX_META))

    # 새 지표의 프롬프트가 늘어난 것은 괜찮고, 이미 쓴 파일이 바뀌면 안 된다.
    new = r.make_meta(settings, "ans", "jud", INDEX_META)
    fewer = old | {"files": {k: v for k, v in old["files"].items() if "relevance" not in k}}
    r.check_same_conditions(fewer, new)
    with pytest.raises(ValueError, match="gold.jsonl"):
        r.check_same_conditions(old, new | {"files": new["files"] | {"data/gold/gold.jsonl": "바뀜"}})


def test_replay_gives_same_scores_without_index(folder, tmp_path, capsys):
    execute(folder)
    path = rp.finish_run(folder, tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "행동: answer → insufficient" in text and "기준 미충족: 기준 2" in text and "근거 없는 주장: 주장 아니오" in text
    assert "질문과 맞지 않음: 딴소리" in text
    assert rp.replay(folder)

    scores = json.loads((folder / "scores.json").read_text(encoding="utf-8"))
    scores["total"]["action_accuracy"] = 1.0
    (folder / "scores.json").write_text(rp.to_json(scores), encoding="utf-8")
    assert not rp.replay(folder)


# --- 사람 채점 ---


def test_sample_is_repeatable_and_hides_judge(folder):
    execute(folder)
    _, _, rows = rp.load_run(folder)
    targets = h.collect_targets("run", rows)
    assert (len(targets["criterion"]), len(targets["claim"])) == (6, 2)
    sample = h.draw_sample(targets, (4, 2))
    assert sample == h.draw_sample(targets, (4, 2))
    assert all(set(row) == set(h.COLUMNS) and row["human"] == "" for row in sample)
    with pytest.raises(ValueError, match="criterion"):
        h.draw_sample(targets, (7, 1))


def test_agreement_uses_matching_verdicts(folder, monkeypatch, tmp_path):
    execute(folder)
    monkeypatch.setattr(h, "RUNS_DIR", folder.parent)
    monkeypatch.setattr(h, "RESAMPLES", 200)
    sample = h.draw_sample(h.collect_targets(folder.name, rp.load_run(folder)[2]), (6, 2))
    path = tmp_path / "tune.csv"
    h.write_labels(path, sample)
    with pytest.raises(ValueError, match="덮어쓰지"):
        h.write_labels(path, sample)
    with pytest.raises(ValueError, match="확인할 줄: 2"):
        h.read_labels(path)

    # 가짜 Judge는 번호 0에 예, 1에 아니오를 준다. 사람이 하나만 다르게 채점한 상황을 만든다.
    labels = [row | {"human": "예" if str(row["number"]) == "0" else "아니오"} for row in sample]
    labels[0]["human"] = "아니오" if labels[0]["human"] == "예" else "예"
    text = h.write_agreement("tune", h.compare_with_judge(labels))
    assert "| 전체 | 7/8 |" in text and "다르게 판정한 1건" in text


def test_resume_command_uses_running_python(monkeypatch):
    monkeypatch.setattr("sys.executable", str(r.record.ROOT / ".venv" / "Scripts" / "python.exe"))
    command = r.resume_command("실행1").replace("\\", "/")
    assert command == ".venv/Scripts/python.exe -m evals.run --resume 실행1"
