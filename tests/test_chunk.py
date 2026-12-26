import re

from bs4 import BeautifulSoup

from rag import chunk as c
from rag.collect import RAW_DIR, load_sources

ROW = {"doc_id": "d1", "title": "문서", "page_url": "u", "as_of": "2026-11-30"}


def p(level: int, text: str) -> str:
    return f'<p class="plv{level} ovmkp{level}">{text}</p>'


def make(*parts: str) -> list[c.Chunk]:
    return c.chunk_document(ROW, f"<body>{''.join(parts)}</body>".encode())


def squeeze(text: str) -> str:
    return re.sub(r"\s+", "", text)


def test_one_chunk_per_heading_with_path():
    chunks = make(p(1, "□ 상위"), p(2, "○ 하나"), p(3, "- 가"), p(2, "○ 둘"), p(3, "- 나"), p(1, "□ 다음"), p(3, "- 다"))
    assert [chunk.text for chunk in chunks] == [
        "문서 > 상위 > 하나\n- 가",
        "문서 > 상위 > 둘\n- 나",
        "문서 > 다음\n- 다",
    ]
    assert [chunk.chunk_id for chunk in chunks] == ["d1#01", "d1#02", "d1#03"]
    assert chunks[0].section_path == "상위 > 하나"


def test_regulation_button_is_removed():
    chunks = make(p(2, "○ 제목"), p(3, '- <a class="btrCard">규제</a><a>「고용보험법」</a>'))
    assert chunks[0].text.endswith("- 「고용보험법」")


def test_list_that_fits_is_moved_whole_instead_of_being_cut():
    filler = p(3, "- " + "가" * 600)
    items = [p(4, f"ㆍ 조건{i} " + "나" * 60) for i in range(5)]
    chunks = make(p(2, "○ 제목"), filler, p(3, "- 다음을 모두 갖출 것"), *items)
    assert len(chunks) == 2
    assert "모두 갖출 것" in chunks[1].text
    assert all(f"조건{i}" in chunks[1].text for i in range(5))


def test_too_long_list_is_cut_between_items_and_repeats_first_line():
    items = [p(4, f"ㆍ 조건{i} " + "나" * 200) + p(5, f"√ 하위{i}") for i in range(8)]
    chunks = make(p(2, "○ 제목"), p(3, "- 다음의 어느 하나에 해당하는 경우"), *items)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.text) <= c.MAX_CHARS
        assert "다음의 어느 하나" in chunk.text
    for i in range(8):  # 하위 항목은 자기 상위 항목과 같은 청크에 있다.
        assert sum(f"조건{i} " in chunk.text and f"하위{i}" in chunk.text for chunk in chunks) == 1


def test_table_keeps_merged_and_equal_cells():
    table = """<div class="tplv3"><table>
      <tr><td colspan="2" rowspan="2">구분</td><td colspan="2">기간</td></tr>
      <tr><td>1년 미만</td><td>1년 이상</td></tr>
      <tr><td rowspan="2">나이</td><td>50세 미만</td><td>120일</td><td>120일</td></tr>
      <tr><td>50세 이상</td><td>120일</td><td>180일</td></tr>
    </table></div>"""
    chunks = make(p(2, "○ 제목"), table)
    assert chunks[0].text.split("\n")[1:] == [
        "구분 | 기간",
        "구분 | 1년 미만 | 1년 이상",
        "나이 | 50세 미만 | 120일 | 120일",
        "나이 | 50세 이상 | 120일 | 180일",
    ]


def test_real_documents_lose_no_paragraph():
    rows = load_sources()
    chunks = c.chunk_all(rows)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert chunks == c.chunk_all(rows)
    for row in rows:
        body = squeeze("".join(chunk.text for chunk in chunks if chunk.doc_id == row["doc_id"]))
        soup = BeautifulSoup((RAW_DIR / f"{row['doc_id']}.html").read_bytes(), "html.parser")
        for button in soup.select("a.btrCard"):
            button.decompose()
        for tag in soup.find_all("p"):
            assert squeeze(tag.get_text()).lstrip("□○") in body
