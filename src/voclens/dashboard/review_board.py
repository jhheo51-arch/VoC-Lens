"""가상 리뷰 검토 보드. 서버 DB에 방문자의 판단을 저장하지 않는다."""
from voclens.config import REPO_ROOT


def board_html() -> str:
    """로컬 정적 파일을 인라인으로 묶어 Streamlit 프레임에 표시한다."""
    folder = REPO_ROOT / "app" / "review_board"
    html = (folder / "index.html").read_text(encoding="utf-8")
    html = html.replace('<link rel="stylesheet" href="board.css">',
                        '<style>' + (folder / "board.css").read_text(encoding="utf-8") + '</style>')
    for name in ("sample.js", "core.js", "board.js"):
        html = html.replace(f'<script src="{name}"></script>',
                            '<script>' + (folder / name).read_text(encoding="utf-8") + '</script>')
    return html


def render_board() -> None:
    import streamlit.components.v1 as components
    components.html(board_html(), height=1500, scrolling=True)
