"""평가 지표를 계산한다. 모델을 부르지 않으므로 저장한 결과로 언제든 다시 계산할 수 있다."""

from evals.dataset import Evidence, Item, squeeze
from rag.chunk import Chunk


def has_evidence(chunk: Chunk, evidence: Evidence) -> bool:
    return chunk.doc_id == evidence.doc_id and squeeze(evidence.quote) in squeeze(chunk.text)


def recall(item: Item, chunks: list[Chunk]) -> float | None:
    """필요한 근거 중 검색된 청크에 들어 있는 비율. 근거가 없는 문항은 계산하지 않는다."""
    if not item.evidence:
        return None
    found = [any(has_evidence(chunk, evidence) for chunk in chunks) for evidence in item.evidence]
    return sum(found) / len(found)


def reciprocal_rank(item: Item, chunks: list[Chunk]) -> float | None:
    """근거가 처음 나온 순위의 역수. 1위면 1, 2위면 0.5, 없으면 0이다."""
    if not item.evidence:
        return None
    for rank, chunk in enumerate(chunks, 1):
        if any(has_evidence(chunk, evidence) for evidence in item.evidence):
            return 1 / rank
    return 0.0
