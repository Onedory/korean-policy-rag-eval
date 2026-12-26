"""답변 모델과 Judge를 실제로 호출해 연결, 구조화 출력, 모델 ID, 토큰 수를 확인한다.

비교 후보가 .env에 있으면 함께 확인한다. 유료 호출은 정상이면 모델마다 1회다.
형식 오류로 재시도와 대체 방식까지 모두 쓰면 모델마다 최대 4회, 네 모델이면 16회다.
"""

import sys
from pathlib import Path
from typing import Literal

# scripts/ 안의 파일을 직접 실행해도 app과 rag를 찾게 한다.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, ConfigDict  # noqa: E402

from app.config import (  # noqa: E402
    ConfigError,
    ModelConfig,
    load_compare_config,
    load_env_file,
    load_model_config,
)
from rag.llm import LLMClient, LLMError, LLMOutputError, LLMResult  # noqa: E402

MESSAGES = [{"role": "user", "content": "연결 확인입니다. action은 answer로, message는 짧은 인사로 채우세요."}]


class SmokeReply(BaseModel):
    # strict 구조화 출력은 정해진 필드 외의 값을 금지해야 한다.
    model_config = ConfigDict(extra="forbid")

    action: Literal["answer", "clarify", "insufficient"]
    message: str


def show_available_models(client: LLMClient) -> None:
    """모델 ID를 고를 때 참고할 목록이다. 지원하지 않는 주소일 수 있어 실패해도 계속한다."""
    try:
        print("  사용 가능한 모델 ID:", ", ".join(client.list_models()))
    except LLMError as error:
        print("  모델 목록 조회 안 됨:", error)


def ask_with_fallback(client: LLMClient) -> tuple[str, LLMResult]:
    """구조화 출력을 먼저 시도하고, 지원하지 않을 때만 지시문 방식을 시도한다."""
    try:
        return "구조화 출력(json_schema)", client.ask(MESSAGES, SmokeReply)
    except LLMError as error:
        if not isinstance(error, LLMOutputError) and error.status not in (400, 422):
            raise
        print("  구조화 출력 실패:", error)
    return "JSON 지시문", client.ask(MESSAGES, SmokeReply, use_schema=False)


def check_connection(config: ModelConfig) -> bool:
    client = LLMClient(config)
    print("  요청한 모델 ID:", config.model)
    show_available_models(client)
    try:
        method, result = ask_with_fallback(client)
    except LLMError as error:
        print("  실패:", error)
        return False

    print("  성공한 방식:", method)
    print("  응답의 모델 ID:", result.model or "N/A")
    print("  받은 값:", result.parsed.model_dump())
    print(f"  토큰: 입력 {result.input_tokens or 'N/A'}, 출력 {result.output_tokens or 'N/A'}")
    print("  호출 횟수:", len(result.responses))
    return True


def check_required(role: str) -> bool:
    print(f"\n[{role}]")
    try:
        config = load_model_config(role)
    except ConfigError as error:
        print("  설정 오류:", error)
        return False
    return check_connection(config)


def check_compare(role: str) -> bool:
    """설정이 올바르면 True. 비교 후보의 연결은 필수가 아니어서 실패해도 True다."""
    print(f"\n[COMPARE_{role}] 선택")
    try:
        config = load_compare_config(role)
    except ConfigError as error:
        print("  설정 오류:", error)
        return False
    if config is None:
        print("  건너뜀: 비교 후보가 비어 있습니다.")
    else:
        check_connection(config)
    return True


def main() -> int:
    # 터미널이 표시하지 못하는 문자가 와도 중단되지 않게 한다.
    sys.stdout.reconfigure(errors="replace")
    load_env_file()
    # 비교 후보에 문제가 있어도 필수 모델의 결과가 먼저 나오게 한다.
    required_ok = all([check_required("ANSWER"), check_required("JUDGE")])
    compare_ok = all([check_compare("ANSWER"), check_compare("JUDGE")])

    print("\n결과:", "필수 두 모델 모두 성공" if required_ok else "실패한 필수 모델이 있음")
    if not compare_ok:
        print("비교 후보의 설정 오류를 고치세요.")
    return 0 if required_ok and compare_ok else 1


if __name__ == "__main__":
    sys.exit(main())
