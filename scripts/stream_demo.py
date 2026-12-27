"""켜져 있는 서버에 질문을 보내고, 답이 오는 대로 보여 준다. 이벤트마다 걸린 시간도 적는다.

python scripts/stream_demo.py "실업급여는 언제까지 신청해야 해요?"
"""

import argparse
import json
import sys
import time

import httpx

URL = "http://127.0.0.1:8000/ask/stream"
STEPS = {"searching": "문서를 찾는 중", "writing": "답을 쓰는 중"}


def main() -> int:
    parser = argparse.ArgumentParser(description="스트리밍 확인")
    parser.add_argument("question")
    question = parser.parse_args().question
    sys.stdout.reconfigure(errors="replace")

    start, first_text, name = time.perf_counter(), None, ""
    with httpx.stream("POST", URL, json={"question": question}, timeout=120) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line.startswith("event: "):
                name = line.removeprefix("event: ")
                continue
            if not line.startswith("data: "):
                continue
            data, seconds = json.loads(line.removeprefix("data: ")), time.perf_counter() - start
            if name == "status":
                print(f"[{seconds:.1f}초] {STEPS[data['step']]}")
            elif name == "sources":
                print(f"[{seconds:.1f}초] {data['action']}, 확인한 출처 {len(data['citations'])}개\n")
            elif name == "delta":
                first_text = first_text or seconds
                print(data["text"], end="", flush=True)
            elif name == "done":
                print(f"\n\n첫 글자 {first_text:.1f}초, 전체 {seconds:.1f}초")
            elif name == "error":
                print(f"[{seconds:.1f}초] 오류: {data['detail']}")
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
