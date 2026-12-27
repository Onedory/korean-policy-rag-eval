"""원문 HTML을 소제목 단위의 청크로 나눈다.

python -m rag.chunk 722-2-3-1    문서 하나가 어떻게 나뉘는지 본다
"""

import re
import sys
from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup, Tag

from rag.collect import RAW_DIR, load_sources

# 약 500토큰. 한국어는 1토큰이 약 1.9자다. 두 임베딩 모델의 토크나이저가 다르므로
# 글자 수로 나눠야 같은 청크로 비교할 수 있다. 실제 토큰 수는 rag.ingest가 보여준다.
MAX_CHARS = 900

# 원문의 개요 단계: 1 □ 상위 제목, 2 ○ 소제목, 3 - 항목, 4 ㆍ, 5 √ 하위 항목
TOPIC_LEVEL, HEADING_LEVEL, ITEM_LEVEL = 1, 2, 3


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section_path: str
    text: str
    page_url: str
    as_of: str


@dataclass(frozen=True)
class Line:
    level: int
    text: str


# 함께 있어야 뜻이 통하는 줄의 묶음: 항목 하나와 그 하위 목록, 또는 상자 하나
Unit = list[Line]


# --- HTML 읽기 ---


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def level_of(tag: Tag, default: int) -> int:
    """plv3, tplv2 같은 클래스 이름에서 개요 단계를 읽는다."""
    match = re.search(r"\bt?plv(\d)", " ".join(tag.get("class", [])))
    return int(match[1]) if match else default


def read_table(table: Tag) -> str:
    """표를 '값 | 값' 줄로 바꾼다. 아래로 합쳐진 칸은 줄마다 반복해 한 줄만 읽어도 뜻이 통하게 한다."""
    # 옆으로 합쳐진 칸의 나머지는 None으로 두어, 값이 우연히 같은 옆 칸과 구분한다.
    grid: dict[tuple[int, int], str | None] = {}
    rows = table.find_all("tr")
    for r, row in enumerate(rows):
        c = 0
        for cell in row.find_all(["td", "th"], recursive=False):
            while (r, c) in grid:
                c += 1
            height, width = int(cell.get("rowspan", 1)), int(cell.get("colspan", 1))
            for dr in range(height):
                for dc in range(width):
                    grid[r + dr, c + dc] = clean(cell.get_text(" ")) if dc == 0 else None
            c += width
    lines = []
    for r in range(len(rows)):
        cells = [grid[key] for key in sorted(grid) if key[0] == r]
        lines.append(" | ".join(cell for cell in cells if cell is not None))
    return "\n".join(lines)


def read_box(box: Tag) -> Unit:
    """상자(참고, Q&A, 표)를 줄로 읽는다. 표는 중간에서 잘리지 않게 한 줄로 취급한다."""
    lines = []
    for tag in box.find_all(["p", "table"]):
        if tag.find_parent("table"):
            continue
        text = read_table(tag) if tag.name == "table" else clean(tag.get_text())
        if text:
            lines.append(Line(level_of(tag, ITEM_LEVEL), text))
    return lines


def read_sections(html: bytes) -> list[tuple[list[str], list[Unit]]]:
    """문서를 (제목 경로, 묶음 목록)으로 나눈다."""
    soup = BeautifulSoup(html, "html.parser")
    # 법령 링크 앞의 '규제' 버튼은 본문이 아니다.
    for button in soup.select("a.btrCard"):
        button.decompose()

    sections: list[tuple[list[str], list[Unit]]] = [([], [])]
    for tag in soup.body.find_all(["p", "div"], recursive=False):
        path, units = sections[-1]
        level = level_of(tag, ITEM_LEVEL)
        text = clean(tag.get_text())
        if not text:
            continue
        if tag.name == "div":
            units.append(read_box(tag))
        elif level <= HEADING_LEVEL:
            heading = text.lstrip("□○ ")
            sections.append(([heading] if level == TOPIC_LEVEL else [*path[:1], heading], []))
        elif level == ITEM_LEVEL or not units:
            units.append([Line(level, text)])
        else:
            units[-1].append(Line(level, text))
    return [(path, units) for path, units in sections if units]


# --- 크기 맞추기 ---


def render(units: list[Unit]) -> str:
    return "\n".join(line.text for unit in units for line in unit)


def split_unit(unit: Unit, limit: int) -> list[Unit]:
    """한도를 넘는 묶음을 항목 경계에서 나눈다."""
    if len(render([unit])) <= limit or len(unit) == 1:
        return [unit]

    # "다음의 어느 하나에 해당하는 경우" 같은 첫 줄이 없으면 뒤 조각의 뜻을 알 수 없어 반복한다.
    shallowest = min(line.level for line in unit[1:])
    lead = unit[:1] if unit[0].level < shallowest else []
    groups: list[Unit] = []
    for line in unit[len(lead) :]:
        if line.level == shallowest or not groups:
            groups.append([])
        groups[-1].append(line)
    if len(groups) == 1:
        return [unit]
    packed = pack(groups, limit - len(render([lead])))
    return [lead + [line for group in part for line in group] for part in packed]


def pack(units: list[Unit], limit: int) -> list[list[Unit]]:
    """묶음을 순서대로 담다가 한도를 넘으면 새로 시작한다."""
    parts: list[list[Unit]] = []
    for unit in units:
        if parts and len(render([*parts[-1], unit])) <= limit:
            parts[-1].append(unit)
        else:
            parts.append([unit])
    return parts


# --- 청크 만들기 ---


def chunk_document(row: dict, html: bytes, max_chars: int = MAX_CHARS) -> list[Chunk]:
    chunks = []
    for path, units in read_sections(html):
        header = " > ".join([row["title"], *path])
        limit = max_chars - len(header) - 1
        small_units = [piece for unit in units for piece in split_unit(unit, limit)]
        for part in pack(small_units, limit):
            chunks.append(
                Chunk(
                    chunk_id=f"{row['doc_id']}#{len(chunks) + 1:02d}",
                    doc_id=row["doc_id"],
                    title=row["title"],
                    section_path=" > ".join(path),
                    text=f"{header}\n{render(part)}",
                    page_url=row["page_url"],
                    as_of=row["as_of"],
                )
            )
    return chunks


def chunk_all(rows: list[dict], raw_dir: Path = RAW_DIR, max_chars: int = MAX_CHARS) -> list[Chunk]:
    return [
        chunk
        for row in rows
        for chunk in chunk_document(row, (raw_dir / f"{row['doc_id']}.html").read_bytes(), max_chars)
    ]


def main() -> int:
    rows = [row for row in load_sources() if row["doc_id"] in sys.argv[1:]]
    if not rows:
        print("사용법: python -m rag.chunk 문서ID (예: 722-2-3-1)")
        return 1
    for chunk in chunk_all(rows):
        print(f"--- {chunk.chunk_id} ({len(chunk.text)}자)\n{chunk.text}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
