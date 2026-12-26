"""가짜 사이트로 수집과 검사를 확인한다. 실제 사이트에는 접속하지 않는다."""

import hashlib

import httpx
import pytest

from rag import collect as c

PAGE_URL = f"{c.SITE}/CSP/page.do?csmfldSeq=722&csmfldClsfSeq=12&itrfldNo=2&itritmNo=1&itrrlNo=1"
CONTENT_PATH = "/CSA/template/hwp/csm/722/2-1-1-14/parsed/content.view.html"
BODY = f"<html><body><p>{'가' * 600}</p></body></html>\r\n".encode()


def page(path=CONTENT_PATH, title="구직급여 수급자격", as_of="2026-11-30") -> str:
    return (
        f'<iframe src="{path}?v=20261224" title="생활법령 본문: {title}"></iframe>'
        f"<h4>이 정보는 {as_of} 기준으로 작성된 것입니다.</h4>"
    )


def make_row(**values) -> dict:
    row = dict.fromkeys(c.COLUMNS, "")
    row.update(doc_id="722-2-1-1", title="구직급여 수급자격", topic="실업급여", page_url=PAGE_URL)
    return {**row, **values}


def make_fetcher(html=None, body=BODY, robots="User-agent: *", status=200):
    """가짜 사이트에 연결된 fetcher와, 요청 및 대기 기록을 만든다."""
    log = []

    def handler(request):
        log.append(request.url.path)
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text=robots)
        if request.url.path.startswith("/CSA/"):
            return httpx.Response(200, content=body)
        return httpx.Response(status, text=html or page())

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return c.PoliteFetcher(client, sleep=lambda seconds: log.append(seconds)), log


@pytest.fixture
def run(tmp_path):
    def _run(row, fetcher, refresh=False):
        failed = c.collect([row], fetcher, tmp_path, tmp_path / "sources.csv", refresh)
        return failed, tmp_path / "722-2-1-1.html"

    return _run


def test_collects_current_content_and_fills_row(run, tmp_path):
    row = make_row()
    fetcher, log = make_fetcher()
    failed, path = run(row, fetcher)

    assert failed == 0
    assert path.read_bytes() == BODY  # 줄바꿈까지 그대로
    assert row["content_url"] == c.SITE + CONTENT_PATH
    assert row["as_of"] == "2026-11-30"
    assert row["sha256"] == hashlib.sha256(BODY).hexdigest()
    assert row["verified_by"] == ""  # 수집만으로는 대조한 것이 아니다.
    assert c.load_sources(tmp_path / "sources.csv") == [row]
    # robots.txt를 가장 먼저 보고, 이후 모든 요청 앞에 1초 이상 기다린다.
    assert log == ["/robots.txt", c.INTERVAL_SECONDS, "/CSP/page.do", c.INTERVAL_SECONDS, CONTENT_PATH]
    assert c.INTERVAL_SECONDS >= 1


@pytest.mark.parametrize(
    "html",
    [
        "<nav>메뉴만 있음</nav>",
        page() + page(),
        page(path="/CSA/template/hwp/csm/722/2-1-2-3/parsed/content.view.html"),
        page(title="다른 문서"),
        page(as_of="미정"),
    ],
)
def test_unexpected_page_is_a_failure_and_saves_nothing(run, html):
    row = make_row()
    failed, path = run(row, make_fetcher(html)[0])
    assert failed == 1
    assert not path.exists()
    assert row["sha256"] == ""


def test_blocked_access_stops(run):
    with pytest.raises(c.AccessError, match="403"):
        run(make_row(), make_fetcher(status=403)[0])


def test_robots_disallow_stops_before_request(run):
    fetcher, log = make_fetcher(robots="User-agent: *\nDisallow: /CSP/")
    with pytest.raises(c.AccessError, match="robots"):
        run(make_row(), fetcher)
    assert log == ["/robots.txt"]


def test_collected_document_is_skipped_unless_refresh(run):
    row = make_row()
    run(row, make_fetcher()[0])
    fetcher, log = make_fetcher()
    run(row, fetcher)
    assert log == ["/robots.txt"]
    run(row, fetcher, refresh=True)
    assert CONTENT_PATH in log


def test_changed_content_cancels_verification(run):
    row = make_row()
    run(row, make_fetcher()[0])
    row["verified_by"] = "user"
    run(row, make_fetcher()[0], refresh=True)
    assert row["verified_by"] == "user"  # 같은 내용이면 유지
    run(row, make_fetcher(body=BODY + b"new")[0], refresh=True)
    assert row["verified_by"] == ""


@pytest.mark.parametrize(("before", "after"), [("", "auto"), ("auto", "auto"), ("user", "user")])
def test_verify_marks_auto_but_keeps_user(run, tmp_path, before, after):
    row = make_row()
    run(row, make_fetcher()[0])
    row["verified_by"] = before
    assert c.verify([row], make_fetcher()[0], tmp_path, tmp_path / "sources.csv") == 0
    assert c.load_sources(tmp_path / "sources.csv")[0]["verified_by"] == after


@pytest.mark.parametrize("changed", [{"body": BODY + b"new"}, {"html": page(as_of="2027-01-31")}, {"html": "x"}])
def test_verify_reports_difference_without_changing_file(run, tmp_path, changed):
    row = make_row()
    _, path = run(row, make_fetcher()[0])
    row["verified_by"] = "user"
    assert c.verify([row], make_fetcher(**changed)[0], tmp_path, tmp_path / "sources.csv") == 1
    assert row["verified_by"] == ""
    assert path.read_bytes() == BODY


def test_manually_saved_file_is_registered_not_overwritten(run, tmp_path):
    (tmp_path / "722-2-1-1.html").write_bytes(b"manual")
    row = make_row()
    fetcher, log = make_fetcher()
    _, path = run(row, fetcher)
    assert path.read_bytes() == b"manual"
    assert row["sha256"] == hashlib.sha256(b"manual").hexdigest()
    assert log == ["/robots.txt"]


def test_check_row_reports_each_problem(tmp_path):
    row = make_row()
    assert c.check_row(row, tmp_path) == ["원문 파일이 없습니다."]

    (tmp_path / "722-2-1-1.html").write_bytes(BODY)
    good = make_row(sha256=hashlib.sha256(BODY).hexdigest(), as_of="2026-11-30", content_url="u")
    assert c.check_row(good, tmp_path) == []
    assert len(c.check_row({**good, "verified_by": "true"}, tmp_path)) == 1

    (tmp_path / "722-2-1-1.html").write_bytes("<img src='a.png'>짧음".encode())
    assert len(c.check_row(row, tmp_path)) == 5


def test_sources_list_has_30_documents():
    rows = c.load_sources()
    assert list(rows[0]) == c.COLUMNS
    assert len(rows) == len({row["doc_id"] for row in rows}) == c.EXPECTED_DOCS
    assert sum(row["topic"] == "실업급여" for row in rows) == 22
    for row in rows:
        # doc_id와 주소의 번호가 어긋나면 엉뚱한 문서가 저장된다.
        topic, numbers = row["doc_id"].split("-", 1)
        assert c.expected_content_prefix(row["page_url"]) == f"/CSA/template/hwp/csm/{topic}/{numbers}-"
