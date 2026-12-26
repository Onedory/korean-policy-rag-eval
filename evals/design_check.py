"""Gold Set 설계에 쓴 숫자를 다시 계산한다. API와 임베딩 모델은 쓰지 않는다.

python -m evals.design_check
"""

import re
import sys
from collections import defaultdict
from math import comb, factorial
from statistics import mean, median

import numpy as np

from evals.dataset import GOLD_PATH, ORIGINS, PLAN, Item, load_items, squeeze
from rag.chunk import Chunk, chunk_all
from rag.collect import load_sources

TOPIC_PREFIX = "722-"  # 실업급여 문서. 나머지 8개는 인접 주제다.

# 청크 하나에 표현이 여러 번 나와도 1개로 센다.
STRICT = r"다만|다음의 어느 하나|제외"
BROAD = STRICT + r"|경우에는|한정"

# 문항별로 전후를 짝지었을 때 (좋아질 확률, 나빠질 확률). 결과를 보기 전에 정한 가정이다.
SCENARIOS = {
    "+30%p (35% 좋아짐, 5% 나빠짐)": (0.35, 0.05),
    "+30%p (45% 좋아짐, 15% 나빠짐)": (0.45, 0.15),
    "+15%p (20% 좋아짐, 5% 나빠짐)": (0.20, 0.05),
    "차이 없음 (10% 좋아짐, 10% 나빠짐)": (0.10, 0.10),
}
GROUPS = {"되묻기만": 13, "되묻기+거부": 26, "답하기": 44, "Test 전체": 70}


# --- 1. 조건 표현 ---


def count_matches(chunks: list[Chunk], pattern: str) -> int:
    # 첫 줄은 우리가 붙인 제목이므로 본문만 본다.
    return sum(bool(re.search(pattern, chunk.text.split("\n", 1)[1])) for chunk in chunks)


# --- 2. 질문과 근거의 글자 겹침 ---


def bigrams(text: str) -> set[str]:
    letters = re.sub(r"[^0-9A-Za-z가-힣]", "", text)
    return {letters[i : i + 2] for i in range(len(letters) - 1)}


def overlap(item: Item, chunks: list[Chunk]) -> float:
    """질문의 글자쌍 중 근거 청크에도 있는 비율. 근거가 여러 개면 평균한다."""
    question = bigrams(item.question)
    scores = []
    for evidence in item.evidence:
        quote = squeeze(evidence.quote)
        text = next(c.text for c in chunks if c.doc_id == evidence.doc_id and quote in squeeze(c.text))
        scores.append(len(question & bigrams(text)) / len(question))
    return mean(scores)


# --- 3. 개선을 확인할 확률 ---


def bootstrap_detects(n: int, better: int, worse: int) -> bool:
    """n문항을 다시 뽑은 평균 차이의 95% 구간이 0보다 큰지 본다.

    다시 뽑은 합의 분포를 직접 계산하므로 난수가 필요 없다.
    """
    one = np.array([worse, n - better - worse, better]) / n  # 한 문항이 -1, 0, +1일 확률
    total = np.array([1.0])
    for _ in range(n):
        total = np.convolve(total, one)
    return bool(total[: n + 1].sum() < 0.025)  # 합이 0 이하일 확률


def mcnemar_detects(better: int, worse: int) -> bool:
    """결과가 바뀐 문항만으로 하는 정확 McNemar 검정. 양측 유의수준은 0.05다."""
    changed = better + worse
    tail = sum(comb(changed, k) for k in range(worse + 1)) / 2**changed
    return better > worse and 2 * tail < 0.05


def power(n: int, p_better: float, p_worse: float) -> tuple[float, float]:
    """가능한 (좋아진 수, 나빠진 수)를 모두 더해 (부트스트랩, McNemar)의 확인 확률을 구한다."""
    by_bootstrap = by_mcnemar = 0.0
    for better in range(n + 1):
        for worse in range(n - better + 1):
            same = n - better - worse
            ways = factorial(n) // (factorial(better) * factorial(worse) * factorial(same))
            chance = ways * p_better**better * p_worse**worse * (1 - p_better - p_worse) ** same
            by_bootstrap += chance * bootstrap_detects(n, better, worse)
            by_mcnemar += chance * mcnemar_detects(better, worse)
    return by_bootstrap, by_mcnemar


# --- 출력 ---


def show_plan() -> None:
    print("[1] 유형과 출처별 계획 (사람, 문서 기반, 합성)")
    totals = np.zeros(len(ORIGINS), dtype=int)
    for kind in PLAN["dev"]:
        row = np.array(PLAN["dev"][kind]) + np.array(PLAN["test"][kind])
        totals += row
        print(f"  {kind:14}{row[0]:4}{row[1]:4}{row[2]:4}   합계 {row.sum()}")
    print(f"  {'total':14}{totals[0]:4}{totals[1]:4}{totals[2]:4}   합계 {totals.sum()}")


def show_conditions(chunks: list[Chunk]) -> None:
    print("\n[2] 조건, 예외 표현이 있는 실업급여 청크")
    for name, pattern in {"좁게": STRICT, "넓게": BROAD}.items():
        count = count_matches(chunks, pattern)
        print(f"  {name}: {count}/{len(chunks)}개 ({count / len(chunks):.1%})  정규식 {pattern}")


def show_overlap(items: list[Item], chunks: list[Chunk]) -> None:
    print("\n[3] 질문과 근거의 글자쌍 겹침 (answer 문항)")
    groups = defaultdict(list)
    for item in items:
        if item.evidence:
            name = "document (공식 Q&A)" if "Q&A" in item.author else item.origin
            groups[name].append(overlap(item, chunks))
    for name, values in sorted(groups.items()):
        spread = f"중앙값 {median(values):.2f}, 범위 {min(values):.2f}~{max(values):.2f}"
        print(f"  {name}: {len(values)}개, 평균 {mean(values):.2f}, {spread}")


def show_power() -> None:
    print("\n[4] 전후 차이를 확인할 확률 (95% 구간 부트스트랩 / McNemar)")
    for scenario, (p_better, p_worse) in SCENARIOS.items():
        print(f"  {scenario}")
        for name, n in GROUPS.items():
            by_bootstrap, by_mcnemar = power(n, p_better, p_worse)
            print(f"    {name} {n}개: {by_bootstrap:.0%} / {by_mcnemar:.0%}")


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    chunks = [chunk for chunk in chunk_all(load_sources()) if chunk.doc_id.startswith(TOPIC_PREFIX)]
    show_plan()
    show_conditions(chunks)
    show_overlap(load_items(GOLD_PATH), chunks)
    show_power()
    return 0


if __name__ == "__main__":
    sys.exit(main())
