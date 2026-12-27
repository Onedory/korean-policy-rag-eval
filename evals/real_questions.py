"""고용노동부 1350 실시간 상담에 공개된 질문을 모은다. 새 평가 문항의 상황과 말투를 참고하기 위한 것이다.

python -m evals.real_questions practice    연습용. 읽어 보고 안내문을 고칠 때 참고해도 된다
python -m evals.real_questions test        새 Test용. 안내문을 확정하기 전에는 열어 보지 않는다

재배포해도 되는지 확인하지 못했으므로 원문은 data/private/에만 두고 커밋하지 않는다.
"""

import argparse
import html
import json
import random
import re
import sys
import time
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

from evals.record import ROOT

SITE = "https://1350.moel.go.kr"
FOLDER = ROOT / "data" / "private"
SEED = 42
# 목록 한 쪽에 5건, 3,000쪽이면 최근 약 9개월이다.
LAST_PAGE = 3000
PAGES = {"practice": 120, "test": 300}
WAIT_SECONDS = 1.5
KEYWORDS = ("실업", "구직급여", "수급자격", "조기재취업", "이직확인서")


def fetch(client: httpx.Client, path: str) -> BeautifulSoup:
    time.sleep(WAIT_SECONDS)
    response = client.get(SITE + path)
    response.raise_for_status()
    return BeautifulSoup(response.content, "html.parser")


def read_list(page: BeautifulSoup) -> list[tuple[str, str]]:
    """목록에서 (글 번호, 앞부분만 보이는 제목)을 읽는다."""
    found = []
    for tag in page.select("div.detail_position"):
        if match := re.search(r"fn_select\('(\d+)'\)", tag.get("onclick") or ""):
            found.append((match[1], tag.get_text(" ", strip=True)))
    return found


def read_question(page: BeautifulSoup) -> str | None:
    """질문 바로 아래에 '신청일'이 나온다. 이어진 글이 있으면 첫 질문만 쓴다."""
    text = re.sub(r"\s*\n\s*", "\n", page.get_text("\n"))
    match = re.search(r"고객센터 ::\n(.+?)\n신청일 :", text, re.S)
    # 사이트가 특수 문자를 두 번 바꿔 저장해 &#39; 같은 글자가 남는다.
    return re.sub(r"\s+", " ", html.unescape(match[1])).strip() if match else None


def pick_pages(part: str) -> list[int]:
    """새 Test용은 연습용으로 읽은 쪽을 뺀 나머지에서 뽑는다."""
    pages = range(1, LAST_PAGE + 1)
    practice = random.Random(SEED).sample(pages, PAGES["practice"])
    if part == "practice":
        return practice
    return random.Random(SEED).sample(sorted(set(pages) - set(practice)), PAGES["test"])


def known_questions() -> set[str]:
    """이미 모은 글 번호와 질문. 목록이 밀려 같은 글이 다른 쪽에 나오거나, 같은 질문을 다시 올린 경우를 거른다."""
    rows = [json.loads(line) for path in FOLDER.glob("1350_*.jsonl") for line in path.open(encoding="utf-8")]
    return {value for row in rows for value in row.values()}


def main() -> int:
    parser = argparse.ArgumentParser(description="공개 상담 질문 모으기")
    parser.add_argument("part", choices=list(PAGES))
    part = parser.parse_args().part
    sys.stdout.reconfigure(errors="replace")
    path = FOLDER / f"1350_{part}.jsonl"
    if path.exists():
        print("이미 모은 파일이 있습니다:", path.name)
        return 1
    pages = pick_pages(part)
    rows, known = [], known_questions()
    with httpx.Client(timeout=30) as client:
        titles = [entry for page in pages for entry in read_list(fetch(client, f"/rtmlist.do?page={page}&type=ALL"))]
        chosen = [number for number, title in dict(titles).items() if any(word in title for word in KEYWORDS)]
        print(f"목록 {len(titles)}건 중 실업급여 관련 {len(chosen)}건")
        for number in chosen:
            question = None if number in known else read_question(fetch(client, f"/rtmview.do?id={number}"))
            if question and question not in known:
                known.add(question)
                rows.append({"source_id": number, "question": question})
    FOLDER.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8", newline="\n")
    print(f"{len(rows)}건 저장")
    return 0


if __name__ == "__main__":
    sys.exit(main())
