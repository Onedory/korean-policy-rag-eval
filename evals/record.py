"""실행 조건을 기록한다. 같은 조건으로 다시 실행할 수 있게 하기 위한 것이다."""

import hashlib
import json
import subprocess
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs"
PACKAGES = ["sentence-transformers", "transformers", "torch", "faiss-cpu", "numpy"]


def git(*args: str) -> str:
    # --no-optional-locks: 상태만 읽으므로 잠금 파일을 만들지 않는다.
    command = ["git", "--no-optional-locks", "-C", str(ROOT), *args]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    return result.stdout.strip() if result.returncode == 0 else ""


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def conditions(name: str, files: list[Path]) -> dict:
    now = datetime.now().astimezone()
    commit = git("rev-parse", "HEAD")
    return {
        "run_id": f"{name}-{now:%Y%m%d-%H%M%S}",
        "started_at": now.isoformat(timespec="seconds"),
        "git_commit": commit or None,
        "uncommitted_changes": bool(git("status", "--porcelain")) if commit else None,
        "files": {path.relative_to(ROOT).as_posix(): file_hash(path) for path in files},
        "packages": {package: version(package) for package in PACKAGES},
    }


def save(record: dict, base: Path = RUNS_DIR) -> Path:
    folder = base / record["run_id"]
    folder.mkdir(parents=True)
    path = folder / "result.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return path
