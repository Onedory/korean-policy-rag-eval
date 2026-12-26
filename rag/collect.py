"""찾기쉬운 생활법령정보에서 문서 본문을 받아 data/raw/에 저장하고 검사한다.

python -m rag.collect             아직 없는 문서만 받는다
python -m rag.collect --refresh   모두 다시 받는다
python -m rag.collect --verify    저장한 원문을 현재 사이트와 바이트 단위로 대조한다
python -m rag.collect --check     네트워크 없이 저장된 파일만 검사한다

sources.csv의 verified_by는 누가 대조했는지를 뜻한다.
    auto  --verify가 현재 사이트와 바이트를 대조했다
    user  사용자가 화면을 직접 봤다. 코드는 이 값을 새로 적지 않는다
    빈칸  아직 대조하지 않았다
"""

import argparse
import csv
import hashlib
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data" / "sources.csv"
RAW_DIR = ROOT / "data" / "raw"

SITE = "https://www.easylaw.go.kr"
USER_AGENT = "korean-policy-rag-eval/0.1"
INTERVAL_SECONDS = 1.2
EXPECTED_DOCS = 30
MIN_CHARS = 500
VERIFIERS = ("auto", "user")

COLUMNS = [
    "doc_id", "title", "topic", "page_url", "content_url",
    "as_of", "retrieved_at", "sha256", "verified_by", "note",
]  # fmt: skip


class AccessError(Exception):
    """사이트가 요청을 거부했거나 연결되지 않았다. 우회하지 않고 수집을 멈춘다."""


class PageError(Exception):
    """페이지는 받았지만 예상한 구조나 문서가 아니다."""


# --- 문서 목록 ---


def load_sources(path: Path = SOURCES) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def save_sources(rows: list[dict], path: Path = SOURCES) -> None:
    # utf-8-sig: 사용자가 Excel로 열어도 한글이 깨지지 않게 한다.
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


# --- 페이지 해석 ---


def parse_page(html: str, page_url: str) -> dict:
    """현재 화면에서 본문 주소, 제목, 기준일을 찾는다.

    옛 버전 본문도 서버에 남아 있으므로 번호를 추측하지 않고, 화면이 실제로 쓰는 주소를 따른다.
    """
    frames = BeautifulSoup(html, "html.parser").select("iframe[src*='/parsed/content.view.html']")
    if len(frames) != 1:
        raise PageError(f"본문 주소가 1개가 아니라 {len(frames)}개입니다.")

    path = urlsplit(frames[0]["src"]).path
    if not path.startswith(expected_content_prefix(page_url)):
        raise PageError("화면의 본문이 요청한 문서가 아닙니다.")

    as_of = re.search(r"이 정보는 (\d{4}-\d{2}-\d{2}) 기준", html)
    if not as_of:
        raise PageError("기준일을 찾지 못했습니다.")

    title = frames[0].get("title", "").removeprefix("생활법령 본문:").strip()
    return {"content_url": urljoin(SITE, path), "title": title, "as_of": as_of[1]}


def expected_content_prefix(page_url: str) -> str:
    """화면 주소의 번호로 본문 경로의 앞부분을 만든다. 마지막 버전 번호는 알 수 없다."""
    query = parse_qs(urlsplit(page_url).query)
    topic, *numbers = (query[key][0] for key in ("csmfldSeq", "itrfldNo", "itritmNo", "itrrlNo"))
    return f"/CSA/template/hwp/csm/{topic}/{'-'.join(numbers)}-"


def count_chars(content: bytes) -> int:
    """공백을 뺀 본문 글자 수"""
    return len(re.sub(r"\s+", "", BeautifulSoup(content, "html.parser").get_text()))


# --- 수집 ---


class PoliteFetcher:
    """모든 요청 사이에 간격을 두고, robots.txt가 막은 주소는 요청하지 않는다."""

    def __init__(self, client: httpx.Client, sleep=time.sleep):
        self._client = client
        self._sleep = sleep
        self._robots = self._load_robots()

    def get(self, url: str) -> httpx.Response:
        if not self._robots.can_fetch(USER_AGENT, url):
            raise AccessError(f"robots.txt가 허용하지 않는 주소입니다: {url}")
        self._sleep(INTERVAL_SECONDS)
        return self._request(url)

    def _load_robots(self) -> RobotFileParser:
        robots = RobotFileParser()
        robots.parse(self._request(f"{SITE}/robots.txt").text.splitlines())
        return robots

    def _request(self, url: str) -> httpx.Response:
        try:
            response = self._client.get(url)
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            raise AccessError(f"HTTP {error.response.status_code}: {url}") from None
        except httpx.HTTPError as error:
            raise AccessError(f"연결 실패 {type(error).__name__}: {url}") from None
        return response


def fetch_current(row: dict, fetcher: PoliteFetcher) -> tuple[dict, bytes]:
    """현재 화면의 정보와 본문 바이트를 받는다."""
    page = parse_page(fetcher.get(row["page_url"]).text, row["page_url"])
    if page["title"] != row["title"]:
        raise PageError(f"제목이 목록과 다릅니다: {page['title']}")
    return page, fetcher.get(page["content_url"]).content


def collect_one(row: dict, fetcher: PoliteFetcher, raw_dir: Path) -> None:
    """문서 하나를 받아 파일로 저장하고 row를 채운다."""
    page, content = fetch_current(row, fetcher)
    # 해시로 원문을 다시 확인할 수 있게 받은 바이트를 그대로 저장한다.
    (raw_dir / f"{row['doc_id']}.html").write_bytes(content)
    record(row, content, page["content_url"], page["as_of"])


def record(row: dict, content: bytes, content_url: str, as_of: str) -> None:
    digest = hashlib.sha256(content).hexdigest()
    if (row["sha256"], row["as_of"]) != (digest, as_of):
        # 내용이나 기준일이 바뀌었으면 예전에 대조한 결과는 무효다.
        row["verified_by"] = ""
    row.update(
        content_url=content_url,
        as_of=as_of,
        sha256=digest,
        retrieved_at=datetime.now().astimezone().isoformat(timespec="seconds"),
    )


def collect(rows: list[dict], fetcher: PoliteFetcher, raw_dir: Path, sources: Path, refresh: bool) -> int:
    """문서를 차례로 받고 실패한 개수를 돌려준다."""
    failed = 0
    for row in rows:
        path = raw_dir / f"{row['doc_id']}.html"
        if path.exists() and row["sha256"] and not refresh:
            continue
        # 접근이 막혀 사용자가 직접 저장한 파일은 덮어쓰지 않고 그대로 등록한다.
        if path.exists() and not row["sha256"]:
            record(row, path.read_bytes(), row["content_url"], row["as_of"])
            print(f"  직접 저장한 파일 등록  {row['doc_id']}  {row['title']}")
        else:
            try:
                collect_one(row, fetcher, raw_dir)
                print(f"  수집  {row['doc_id']}  {row['title']}")
            except PageError as error:
                failed += 1
                print(f"  실패  {row['doc_id']}  {row['title']}: {error}")
        # 중간에 끊겨도 다음 실행에서 이어받도록 문서마다 저장한다.
        save_sources(rows, sources)
    return failed


# --- 대조 ---


def find_difference(row: dict, fetcher: PoliteFetcher, raw_dir: Path) -> str | None:
    """저장한 원문이 현재 사이트와 다르면 무엇이 다른지 돌려준다."""
    path = raw_dir / f"{row['doc_id']}.html"
    if not path.exists():
        return "원문 파일이 없습니다."
    try:
        page, content = fetch_current(row, fetcher)
    except PageError as error:
        return str(error)
    if content != path.read_bytes():
        return "본문이 현재 사이트와 다릅니다."
    if (page["content_url"], page["as_of"]) != (row["content_url"], row["as_of"]):
        return "본문 주소나 기준일이 현재 사이트와 다릅니다."
    return None


def verify(rows: list[dict], fetcher: PoliteFetcher, raw_dir: Path, sources: Path) -> int:
    """모든 문서를 대조해 verified_by에 기록하고, 다른 문서의 개수를 돌려준다. 원문은 고치지 않는다."""
    different = 0
    for row in rows:
        difference = find_difference(row, fetcher, raw_dir)
        if difference:
            different += 1
            row["verified_by"] = ""
        else:
            # 사용자가 직접 본 기록은 auto로 덮어쓰지 않는다.
            row["verified_by"] = row["verified_by"] or "auto"
        print(f"  {'다름' if difference else '일치'}  {row['doc_id']}  {row['title']}  {difference or ''}".rstrip())
        save_sources(rows, sources)
    return different


# --- 검사 ---


def check_row(row: dict, raw_dir: Path) -> list[str]:
    path = raw_dir / f"{row['doc_id']}.html"
    if not path.exists():
        return ["원문 파일이 없습니다."]

    content = path.read_bytes()
    problems = []
    if hashlib.sha256(content).hexdigest() != row["sha256"]:
        problems.append("원문의 해시가 목록과 다릅니다.")
    if (chars := count_chars(content)) < MIN_CHARS:
        problems.append(f"본문이 {chars}자로 {MIN_CHARS}자보다 짧습니다.")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", row["as_of"]):
        problems.append("기준일이 YYYY-MM-DD 형식이 아닙니다.")
    if not row["content_url"]:
        problems.append("본문 주소가 비어 있습니다.")
    if BeautifulSoup(content, "html.parser").find("img") and not row["note"]:
        problems.append("이미지가 있습니다. 이미지에만 있는 내용을 note에 적으세요.")
    if row["verified_by"] not in ("", *VERIFIERS):
        problems.append("verified_by는 auto, user, 빈칸 중 하나여야 합니다.")
    return problems


def check(rows: list[dict], raw_dir: Path) -> bool:
    """검사 결과를 출력하고 문제가 없으면 True를 돌려준다. 대조 여부는 따로 센다."""
    problems = [f"{row['doc_id']}  {row['title']}: {text}" for row in rows for text in check_row(row, raw_dir)]
    if len({row["doc_id"] for row in rows}) != EXPECTED_DOCS or len(rows) != EXPECTED_DOCS:
        problems.append(f"서로 다른 문서가 {EXPECTED_DOCS}개여야 합니다. 현재 {len(rows)}행입니다.")

    for problem in problems:
        print("  경고 ", problem)
    dates = Counter((row["topic"], row["as_of"] or "없음") for row in rows)
    print("  기준일:", ", ".join(f"{topic} {date} ({count}개)" for (topic, date), count in dates.items()))
    verified = Counter(row["verified_by"] for row in rows)
    print(f"  대조: 사용자 {verified['user']}, 자동 {verified['auto']}, 아직 안 함 {verified['']}")
    print("  검사 결과:", f"문제 {len(problems)}건" if problems else "문제 없음")
    return not problems


def main() -> int:
    parser = argparse.ArgumentParser(description="생활법령 문서 수집과 검사")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--refresh", action="store_true", help="이미 받은 문서도 다시 받는다")
    mode.add_argument("--verify", action="store_true", help="저장한 원문을 현재 사이트와 대조한다")
    mode.add_argument("--check", action="store_true", help="저장된 파일만 검사한다")
    args = parser.parse_args()

    rows = load_sources()
    failed = 0
    if not args.check:
        print("[대조]" if args.verify else "[수집]")
        client = httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30, follow_redirects=True)
        try:
            fetcher = PoliteFetcher(client)
            if args.verify:
                failed = verify(rows, fetcher, RAW_DIR, SOURCES)
            else:
                failed = collect(rows, fetcher, RAW_DIR, SOURCES, args.refresh)
        except AccessError as error:
            print("  중단:", error)
            print("  접근이 막혔다면 브라우저로 본문을 저장해 data/raw/<doc_id>.html에 넣으세요.")
            failed += 1
    print("[검사]")
    ok = check(rows, RAW_DIR)
    return 0 if ok and not failed else 1


if __name__ == "__main__":
    sys.exit(main())
