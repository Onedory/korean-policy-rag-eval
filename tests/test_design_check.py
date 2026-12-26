import random

import pytest

from evals import design_check as c
from rag.chunk import Chunk


def make_chunk(body):
    return Chunk("d#01", "d", "제목", "소제목", f"제외 대상\n{body}", "u", "2026-11-30")


def test_each_chunk_counts_once_and_title_is_ignored():
    chunks = [make_chunk("다만, 다만 제외"), make_chunk("조건이 없는 본문")]
    assert c.count_matches(chunks, c.STRICT) == 1


def test_bigrams_ignore_spaces_and_punctuation():
    assert c.bigrams("실업 급여?") == {"실업", "업급", "급여"}


def test_mcnemar_known_values():
    # 바뀐 문항이 모두 좋아졌을 때 5개면 p=0.0625, 6개면 p=0.03125다.
    assert not c.mcnemar_detects(5, 0)
    assert c.mcnemar_detects(6, 0)
    assert not c.mcnemar_detects(0, 6)


def test_exact_bootstrap_matches_random_bootstrap():
    changes = [1] * 9 + [-1] * 2 + [0] * 15
    rng = random.Random(42)
    not_positive = sum(sum(rng.choices(changes, k=26)) <= 0 for _ in range(10_000)) / 10_000
    assert c.bootstrap_detects(26, 9, 2) == (not_positive < 0.025)


def test_power_grows_with_items_and_covers_all_cases():
    small, large = c.power(6, 0.35, 0.05), c.power(26, 0.35, 0.05)
    assert small[0] < large[0] and small[1] < large[1]
    assert c.power(6, 0.0, 0.0) == (0.0, 0.0)
    assert c.power(26, 1.0, 0.0) == pytest.approx((1.0, 1.0))
