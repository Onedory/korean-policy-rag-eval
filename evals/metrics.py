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


def context_precision(item: Item, chunks: list[Chunk]) -> float | None:
    """근거 청크가 위쪽 순위에 모여 있을수록 높다. Ragas의 Context Precision@K와 같은 식이다.

    근거 청크가 나올 때마다 그 순위까지의 정밀도를 구해 평균한다. 근거가 1위와 3위면 (1/1 + 2/3) / 2다.
    """
    if not item.evidence:
        return None
    precisions = []
    for rank, chunk in enumerate(chunks, 1):
        if any(has_evidence(chunk, evidence) for evidence in item.evidence):
            precisions.append((len(precisions) + 1) / rank)
    return sum(precisions) / len(precisions) if precisions else 0.0


# --- 행동 ---

ACTIONS = ("answer", "clarify", "insufficient")
Pair = tuple[str, str]  # (기대 행동, 실제 행동)


def ratio(count: int, total: int) -> float | None:
    """나눌 대상이 없으면 0이 아니라 None이다. 0으로 쓰면 성능이 나쁜 것처럼 보인다."""
    return count / total if total else None


def average(values: list[float | None]) -> float | None:
    known = [value for value in values if value is not None]
    return sum(known) / len(known) if known else None


def confusion(pairs: list[Pair]) -> dict[str, dict[str, int]]:
    return {expected: {actual: pairs.count((expected, actual)) for actual in ACTIONS} for expected in ACTIONS}


def precision(pairs: list[Pair], action: str) -> float | None:
    """그 행동을 고른 것 중 맞은 비율. 낮으면 쓸데없이 그 행동을 한다는 뜻이다."""
    chosen = [expected for expected, actual in pairs if actual == action]
    return ratio(chosen.count(action), len(chosen))


def action_rate(pairs: list[Pair], expected: str, actual: str) -> float | None:
    """기대 행동이 expected인 문항 중 actual을 고른 비율.

    둘이 같으면 그 행동의 Recall이다. answer 문항에서 insufficient를 고른 비율은 과잉 거부율이다.
    """
    chosen = [chosen for wanted, chosen in pairs if wanted == expected]
    return ratio(chosen.count(actual), len(chosen))


# --- Judge 판정 ---


def yes_rate(verdicts: list[str]) -> float | None:
    return ratio(verdicts.count("예"), len(verdicts))


def cohen_kappa(first: list[str], second: list[str]) -> float | None:
    """우연히 일치할 만큼을 뺀 일치도. 둘 다 한 가지 답만 했으면 계산할 수 없다."""
    total = len(first)
    if total == 0:
        return None
    agreed = sum(a == b for a, b in zip(first, second, strict=True)) / total
    by_chance = sum(first.count(label) * second.count(label) for label in {*first, *second}) / total**2
    return None if by_chance == 1 else (agreed - by_chance) / (1 - by_chance)
