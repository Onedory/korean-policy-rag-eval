"""저장된 원문을 청크로 나누고 임베딩 모델별 색인을 만든다.

python -m rag.ingest
"""

import sys
import time

from app.config import ConfigError, load_embedding_config, load_env_file
from rag.chunk import Chunk, chunk_all
from rag.collect import RAW_DIR, check_row, load_sources
from rag.index import INDEX_DIR, Embedder, build_index, index_path, save_index


def make_chunks() -> list[Chunk]:
    rows = load_sources()
    # 해시가 다른 원문으로 색인하면 평가를 재현할 수 없어 먼저 막는다.
    broken = [row["doc_id"] for row in rows if check_row(row, RAW_DIR)]
    if broken:
        raise ValueError(f"원문에 문제가 있습니다: {', '.join(broken)}. rag.collect --check로 확인하세요.")
    chunks = chunk_all(rows)
    print(f"[청킹] 문서 {len(rows)}개 → 청크 {len(chunks)}개, 가장 긴 청크 {max(len(c.text) for c in chunks)}자")
    return chunks


def ingest_model(name: str, chunks: list[Chunk]) -> None:
    print(f"\n[색인] {name}")
    start = time.perf_counter()
    embedder = Embedder(name)
    print(f"  모델 준비: {time.perf_counter() - start:.1f}초 (처음에는 내려받는 시간 포함)")
    print("  리비전:", embedder.revision)
    print("  프롬프트:", embedder.prompts)
    print("  가장 긴 청크의 토큰 수:", max(embedder.count_tokens([chunk.text for chunk in chunks])))

    start = time.perf_counter()
    index = build_index(chunks, embedder)
    print(f"  색인 시간: {time.perf_counter() - start:.1f}초, 벡터 {index.meta['dimension']}차원")
    save_index(index, index_path(name))


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    load_env_file()
    try:
        config = load_embedding_config()
        chunks = make_chunks()
    except (ConfigError, ValueError) as error:
        print("오류:", error)
        return 1

    failed = 0
    for name in filter(None, [config.model, config.compare_model]):
        try:
            ingest_model(name, chunks)
        except Exception as error:
            # 메모리 부족, 내려받기 실패 등 원인이 다양하다. 한 모델이 실패해도 다른 모델의 색인은 만든다.
            failed += 1
            print(f"  실패: {type(error).__name__}: {str(error)[:300]}")
    print(f"\n저장 위치: {INDEX_DIR.relative_to(INDEX_DIR.parents[1]).as_posix()}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
