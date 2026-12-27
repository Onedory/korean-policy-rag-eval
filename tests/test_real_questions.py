"""공개 상담 질문을 읽는 함수를 확인한다. 실제 사이트에는 접속하지 않는다."""

import random

from bs4 import BeautifulSoup

from evals import real_questions as real

VIEW = "<title>고객센터 ::</title><p>알바를\n 해도 &amp;#39;수급&amp;#39; 되나요?</p><p>신청일 : 2026.10.07</p><p>답변</p><p>신청일 : x</p>"
LIST = """<div class="detail_position" onclick="fn_select('100')">실업급여 문의... </div><div class="detail_position">안내</div>"""


def test_question_is_text_before_first_date():
    assert real.read_question(BeautifulSoup(VIEW, "html.parser")) == "알바를 해도 '수급' 되나요?"


def test_list_gives_number_and_title():
    assert real.read_list(BeautifulSoup(LIST, "html.parser")) == [("100", "실업급여 문의...")]


def test_practice_and_test_pages_do_not_overlap():
    practice, test = real.pick_pages("practice"), real.pick_pages("test")
    assert (len(practice), len(test)) == (120, 300)
    assert not set(practice) & set(test)
    # 처음 모을 때는 sample(…, 120)을 썼다. 순서가 같아야 연습용이 그대로다.
    assert practice == random.Random(real.SEED).sample(range(1, real.LAST_PAGE + 1), 120)
