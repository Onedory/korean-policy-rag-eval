"""실제 상담 질문에서 모자란 유형의 질문을 Qwen으로 만든다. 답변 모델도 Judge도 아닌 모델을 쓴다.

python -m evals.new_questions    유료 호출 28회

무엇을 묻고 무엇이 빠졌는지는 아래 카드가 먼저 정하고, 모델은 질문 글만 쓴다. 그래서 정답을 모델이 정하지 않는다.
옛 100문항과 같은 내용, 답변 안내문의 예시와 비슷한 내용은 카드에 넣지 않았다.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel, ConfigDict

from app.config import ConfigError, load_env_file, load_model_config
from evals.dataset import GOLD_DIR
from evals.judge import PROMPT_DIR
from rag.llm import LLMClient, LLMError

PATH = GOLD_DIR / "qwen_questions.jsonl"
# 카드: (상황, 빠뜨릴 것)
UNCLEAR = [
    ("회사와 안 맞아서 나왔는데 실업급여가 되는지 묻는다", "무엇이 안 맞았는지, 고용보험에 가입한 기간"),
    ("정해진 날짜에 못 가게 됐는데 어떻게 하는지 묻는다", "무슨 날짜인지, 못 가는 이유"),
    ("일을 다시 하게 됐는데 뭘 해야 하는지 묻는다", "취직인지 단기 알바인지, 실업급여를 받는 중인지"),
    ("지원금이 있다고 들었는데 자기도 받을 수 있는지 묻는다", "어떤 지원금인지, 자기의 지금 상황"),
    ("장사가 안되는데 자기도 실업급여가 되는지 묻는다", "폐업했는지, 고용보험에 가입했는지"),
    ("가족 때문에 일을 그만뒀는데 실업급여가 되는지 묻는다", "가족에게 무슨 일이 있는지, 일한 기간"),
    ("안 된다는 통보를 받아서 억울하다며 방법을 묻는다", "무엇이 안 된다는 통보인지, 언제 받았는지"),
    ("그때 신고를 안 했는데 지금이라도 하면 되는지 묻는다", "무엇을 신고하지 않았는지"),
    ("알바를 며칠 했는데 괜찮은지 묻는다", "실업급여를 신청하기 전인지 받는 중인지, 신고했는지"),
    ("회사가 써 준 서류가 사실과 다른데 어떻게 하는지 묻는다", "어떤 서류인지, 무엇이 다른지"),
    ("외국에 나가야 하는데 실업급여는 어떻게 되는지 묻는다", "왜 나가는지, 얼마나 있는지"),
    ("이사를 하게 됐는데 해야 할 일이 있는지 묻는다", "왜 이사하는지, 실업급여를 받는 중인지"),
    ("다른 사람이 대신 가도 되는지 묻는다", "누가 가는지, 무슨 일로 가는지"),
    ("학원에 다니려는데 돈이 나오는지 묻는다", "실업급여를 받는 중인지, 고용센터가 시킨 훈련인지"),
    ("돈이 나오다가 멈췄는데 다시 받을 수 있는지 묻는다", "왜 멈췄는지, 무슨 돈인지"),
    ("월급이 이상하게 들어와서 회사를 나가려는데 실업급여가 되는지 묻는다", "못 받은 것인지 깎인 것인지, 얼마 동안 그랬는지"),
    ("회사가 없어진다는데 자기는 어떻게 되는지 묻는다", "문을 닫는지 합쳐지는지 옮기는지, 이미 그만뒀는지"),
    ("쉬다가 그대로 그만두면 실업급여가 되는지 묻는다", "왜 쉬고 있는지, 왜 그만두려는지"),
    ("잘렸는데 실업급여가 되는지 묻는다", "왜 잘렸는지, 일한 기간"),
    ("기간을 늘릴 수 있다고 들었는데 자기도 되는지 묻는다", "무슨 기간인지, 늘리려는 이유"),
    ("상황이 바뀌었는데 말해야 하는지 묻는다", "무엇이 바뀌었는지"),
    ("하는 일이 따로 있는데 실업급여가 되는지 묻는다", "사업인지 알바인지, 얼마나 일하는지"),
    ("이번에 횟수를 못 채웠는데 어떻게 되는지 묻는다", "무슨 횟수인지, 못 채운 이유"),
]
ALL_SAID = "없음. 상황에 적힌 사정을 모두 쓴다"
CLEAR = [
    "실업급여를 받는 중에 아기를 낳아서 한 달 동안 구직활동을 못 했다. 그 기간에 받을 수 있는 돈이 있는지 묻는다",
    "실업급여를 받다가 먼 지역에 있는 회사에 2년 계약으로 취직해서 이사했다. 이사 비용을 받을 수 있는지 묻는다",
    "고용보험에 3년 가입한 가게 사장인데 여섯 달 내내 적자라서 문을 닫으려 한다. 실업급여가 되는지 묻는다",
    "실업급여를 받으면서 알바한 것을 두 번 숨겼다가 걸렸다. 그때 받은 돈만 돌려주면 끝나는지 묻는다",
    "고용센터가 받으라고 한 직업훈련을 다니고 있다. 훈련받는 날에 따로 나오는 돈이 있는지 묻는다",
]
CARDS = [*UNCLEAR, *((situation, ALL_SAID) for situation in CLEAR)]
# Qwen3.6은 기본으로 생각하는 글을 먼저 쓴다. 짧은 질문만 필요해 끄고, 제작사가 권한 표본 설정을 쓴다.
OPTIONS = {
    "chat_template_kwargs": {"enable_thinking": False},
    "temperature": 0.7,
    "top_p": 0.8,
    "presence_penalty": 1.5,
}


class Questions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    first: str
    second: str


def write_questions(client: LLMClient, card: tuple[str, str]) -> dict:
    prompt = (PROMPT_DIR / "generate_question.md").read_text(encoding="utf-8")
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"상황: {card[0]}\n빠뜨릴 것: {card[1]}"},
    ]
    result = client.ask(messages, Questions)
    return {"situation": card[0], "missing": card[1], "model": result.model, **result.parsed.model_dump()}


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    load_env_file()
    if PATH.exists():
        print("이미 만든 파일이 있습니다:", PATH.name)
        return 1
    try:
        client = LLMClient(load_model_config("GENERATOR"), options=OPTIONS)
        with ThreadPoolExecutor(4) as pool:
            rows = list(pool.map(lambda card: write_questions(client, card), CARDS))
    except (ConfigError, LLMError) as error:
        print("오류:", error)
        return 1
    PATH.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8", newline="\n")
    for row in rows:
        print(f"\n[{row['situation']}] 빠뜨릴 것: {row['missing']}\n  1. {row['first']}\n  2. {row['second']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
