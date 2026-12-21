import pytest

from repo_ready.upgrade_risk_matrix_html import (
    RepoRiskRow,
    render_upgrade_risk_matrix_html,
)


def _row(**overrides):
    values = {
        "repo": "payments",
        "eol_risk": "low",
        "determinism_score": 100,
        "breaking_api_count": 0,
        "wave_count": 1,
    }
    values.update(overrides)
    return RepoRiskRow(**values)


def test_render_is_self_contained_html():
    page = render_upgrade_risk_matrix_html([_row()])
    assert page.startswith("<!DOCTYPE html>")
    assert page.rstrip().endswith("</html>")
    assert "<style>" in page
    assert "<script" not in page
    assert "<link" not in page
    assert "http://" not in page and "https://" not in page
    assert "<h1>Modernization Risk Matrix</h1>" in page


def test_render_shows_every_dimension_and_totals():
    page = render_upgrade_risk_matrix_html(
        [
            _row(eol_risk="critical", determinism_score=72.5, breaking_api_count=14, wave_count=5),
            _row(repo="auth", breaking_api_count=3, wave_count=2),
        ]
    )
    assert (
        '<tr><th scope="row">payments</th><td class="bad">critical</td>'
        '<td class="bad">72.5%</td><td class="bad">14</td><td class="bad">5</td></tr>'
    ) in page
    assert (
        '<tr><th scope="row">auth</th><td class="good">low</td>'
        '<td class="good">100.0%</td><td class="warn">3</td><td class="warn">2</td></tr>'
    ) in page
    assert "2 repositories - 17 breaking APIs - 7 estimated Verified Swarm waves" in page


@pytest.mark.parametrize(
    ("score", "cell"),
    [
        (95, '<td class="good">95.0%'),
        (94.99, '<td class="warn">94.9%'),
        (80, '<td class="warn">80.0%'),
        (79.99, '<td class="bad">79.9%'),
        (None, '<td class="muted">not measured'),
    ],
)
def test_render_determinism_bands(score, cell):
    assert cell in render_upgrade_risk_matrix_html([_row(determinism_score=score)])


def test_render_orders_most_urgent_first_without_mutating_input():
    rows = [
        _row(repo="e-low"),
        _row(repo="d-unknown", eol_risk="unknown"),
        _row(repo="c-high-stable", eol_risk="high"),
        _row(repo="b-high-flaky", eol_risk="high", determinism_score=50),
        _row(repo="a-critical", eol_risk="critical"),
    ]
    original = list(rows)
    page = render_upgrade_risk_matrix_html(iter(rows))
    names = ["a-critical", "b-high-flaky", "c-high-stable", "d-unknown", "e-low"]
    positions = [page.index(name) for name in names]
    assert positions == sorted(positions)
    assert page == render_upgrade_risk_matrix_html(reversed(rows))
    assert rows == original


def test_render_escapes_untrusted_text():
    page = render_upgrade_risk_matrix_html(
        [_row(repo="<script>alert('x')</script>")], title='"<b>&'
    )
    assert "<script>" not in page
    assert "&lt;script&gt;alert(&#x27;x&#x27;)&lt;/script&gt;" in page
    assert "<h1>&quot;&lt;b&gt;&amp;</h1>" in page


def test_render_empty_rows_and_blank_title():
    page = render_upgrade_risk_matrix_html([], title="  ")
    assert "<h1>Modernization Risk Matrix</h1>" in page
    assert "No repositories assessed." in page
    assert "0 repositories" in page
    assert "<table>" not in page


def test_render_rejects_bad_arguments():
    with pytest.raises(TypeError):
        render_upgrade_risk_matrix_html([{"repo": "x"}])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        render_upgrade_risk_matrix_html([], title=3)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"repo": " "}, ValueError),
        ({"repo": None}, TypeError),
        ({"eol_risk": "urgent"}, ValueError),
        ({"eol_risk": None}, TypeError),
        ({"determinism_score": 101}, ValueError),
        ({"determinism_score": float("nan")}, ValueError),
        ({"determinism_score": "90"}, TypeError),
        ({"breaking_api_count": -1}, ValueError),
        ({"wave_count": 1.5}, TypeError),
        ({"wave_count": True}, TypeError),
    ],
)
def test_row_rejects_invalid_values(overrides, error):
    with pytest.raises(error):
        _row(**overrides)
