from pathlib import Path


def test_index_contains_polished_dashboard_sections():
    html = Path("web/static/index.html").read_text(encoding="utf-8")

    assert "hero-panel" in html
    assert "quick-stats" in html
    assert "workflow-steps" in html
    assert "insight-grid" in html
