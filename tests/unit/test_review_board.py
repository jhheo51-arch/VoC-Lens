from voclens.dashboard.review_board import board_html


def test_board_bundles_only_local_assets():
    html = board_html()
    assert '<script src=' not in html
    assert 'href="board.css"' not in html
    assert 'voclens:review-board:' in html
    assert '기존 분석 모델을 실행한 결과나 정확도 평가 자료가 아닙니다' in html
    assert '저장 당시 검토 근거 펼치기' in html


def test_review_page_runs_without_sample_database():
    from streamlit.testing.v1 import AppTest
    from voclens.config import REPO_ROOT

    app = AppTest.from_file(str(REPO_ROOT / 'app' / 'streamlit_app.py'))
    app.query_params['view'] = 'review'
    app.run(timeout=30)
    assert not app.exception
    assert app.radio[0].value == '근거 검토'
    assert len(app.get('iframe')) == 1
