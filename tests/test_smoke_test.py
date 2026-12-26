"""연결 확인 스크립트의 흐름을 가짜 서버로 확인한다. .env와 실제 API는 쓰지 않는다."""

import json

import httpx
import pytest

from rag.llm import LLMClient
from scripts import smoke_test

SECRET = "secret-key-123"


def fake_server(request):
    """broken 모델만 실패하고 나머지는 정상으로 답한다."""
    if request.method == "GET":
        return httpx.Response(404)
    if json.loads(request.content)["model"] == "broken":
        return httpx.Response(500, text="server error")
    content = '{"action": "answer", "message": "hi"}'
    return httpx.Response(200, json={"model": "served", "choices": [{"message": {"content": content}}]})


@pytest.fixture
def run(monkeypatch, capsys):
    """필수 모델은 채우고, 넘겨받은 변수로 덮어쓴 뒤 실행해 (종료 코드, 출력)을 돌려준다."""
    monkeypatch.setattr(smoke_test, "load_env_file", lambda: None)
    monkeypatch.setattr(
        smoke_test, "LLMClient", lambda config: LLMClient(config, httpx.MockTransport(fake_server))
    )

    def _run(**overrides):
        values = {"ELICE_API_KEY": SECRET}
        for role in ("ANSWER", "JUDGE", "COMPARE_ANSWER", "COMPARE_JUDGE"):
            required = not role.startswith("COMPARE")
            values[f"{role}_BASE_URL"] = "https://test/v1" if required else ""
            values[f"{role}_MODEL"] = "good" if required else ""
        for name, value in {**values, **overrides}.items():
            monkeypatch.setenv(name, value)
        code = smoke_test.main()
        output = capsys.readouterr().out
        assert SECRET not in output
        return code, output

    return _run


def test_empty_compare_models_are_skipped(run):
    code, output = run()
    assert code == 0
    assert output.count("건너뜀") == 2
    assert output.count("응답의 모델 ID: served") == 2


def test_compare_model_is_checked_together(run):
    code, output = run(COMPARE_ANSWER_BASE_URL="https://test/v1", COMPARE_ANSWER_MODEL="other")
    assert code == 0
    assert "요청한 모델 ID: other" in output
    assert output.count("응답의 모델 ID: served") == 3


def test_failed_compare_model_does_not_fail_required_ones(run):
    code, output = run(COMPARE_JUDGE_BASE_URL="https://test/v1", COMPARE_JUDGE_MODEL="broken")
    assert code == 0
    assert "HTTP 500" in output
    assert "필수 두 모델 모두 성공" in output


def test_half_filled_compare_model_is_an_error_after_required_results(run):
    code, output = run(COMPARE_ANSWER_MODEL="other")
    assert code == 1
    assert "설정 오류: COMPARE_ANSWER_BASE_URL" in output
    assert "필수 두 모델 모두 성공" in output


def test_failed_required_model_fails(run):
    code, output = run(JUDGE_MODEL="broken")
    assert code == 1
    assert "실패한 필수 모델이 있음" in output
