"""0단계: 저장소 구조와 실행 환경이 준비됐는지 확인한다."""

import importlib
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def read_lines(name: str) -> list[str]:
    """주석과 빈 줄을 뺀 설정 파일의 줄을 돌려준다."""
    lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def test_python_version():
    assert sys.version_info[:2] == (3, 11)


@pytest.mark.parametrize(
    "folder",
    ["prompts", "data/raw", "data/gold", "data/labels", "runs", "reports", "scripts"],
)
def test_folder_exists(folder):
    assert (ROOT / folder).is_dir()


@pytest.mark.parametrize("package", ["app", "rag", "evals"])
def test_package_can_be_imported(package):
    importlib.import_module(package)


@pytest.mark.parametrize("requirement", read_lines("requirements.txt"))
def test_installed_version_matches_requirements(requirement):
    name, expected = requirement.split("==")
    # torch는 설치 경로에 따라 "2.x.y+cpu"처럼 빌드 표시가 붙으므로 뗀다.
    assert version(name).split("+")[0] == expected


def test_env_example_has_all_keys_and_no_secret():
    values = dict(line.split("=", 1) for line in read_lines(".env.example"))
    assert set(values) == {
        "ELICE_API_KEY",
        "ANSWER_BASE_URL",
        "ANSWER_MODEL",
        "JUDGE_BASE_URL",
        "JUDGE_MODEL",
        "COMPARE_ANSWER_BASE_URL",
        "COMPARE_ANSWER_MODEL",
        "COMPARE_JUDGE_BASE_URL",
        "COMPARE_JUDGE_MODEL",
        "EMBEDDING_MODEL",
        "COMPARE_EMBEDDING_MODEL",
        "GENERATOR_BASE_URL",
        "GENERATOR_MODEL",
    }
    assert values["ELICE_API_KEY"] == ""


@pytest.fixture(scope="module")
def ignore_repo(tmp_path_factory):
    """.gitignore만 복사한 임시 저장소. 실제 저장소의 상태에 영향받지 않게 한다."""
    repo = tmp_path_factory.mktemp("ignore_repo")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    shutil.copy(ROOT / ".gitignore", repo)
    return repo


@pytest.mark.parametrize(
    ("path", "ignored"),
    [
        (".env", True),
        (".env.local", True),
        (".venv/pyvenv.cfg", True),
        ("assignment.pdf", True),
        ("data/index/chunks.faiss", True),
        ("models/model.safetensors", True),
        (".env.example", False),
        ("data/raw/page.html", False),
        ("runs/example/responses.jsonl", False),
    ],
)
def test_gitignore(ignore_repo, path, ignored):
    result = subprocess.run(["git", "-C", str(ignore_repo), "check-ignore", "-q", path])
    assert (result.returncode == 0) == ignored
