import pytest

from repo_ready.campaign_portfolio_html import (
    PortfolioSummary,
    render_campaign_portfolio_html,
    summarize_portfolio,
)


def _portfolio(**overrides):
    portfolio = {
        "campaign": "Q3 modernization",
        "currency": "USD",
        "budget": 250000,
        "workstreams": [
            {
                "name": "payments",
                "owner": "team-payments",
                "backlog_items": 40,
                "submitted": 30,
                "accepted": 24,
                "merged_without_repair": 20,
                "exceptions": 2,
                "spend": 120000,
            },
            {
                "name": "auth",
                "owner": "team-auth",
                "backlog_items": 10,
                "submitted": 8,
                "accepted": 8,
                "merged_without_repair": 8,
                "exceptions": 0,
                "spend": 30000,
            },
        ],
        "exceptions": [
            {
                "id": "EX-2",
                "workstream": "payments",
                "summary": "flaky integration suite",
                "severity": "high",
                "status": "open",
            },
            {
                "id": "EX-1",
                "workstream": "auth",
                "summary": "legacy token format",
                "severity": "low",
                "status": "closed",
            },
        ],
    }
    portfolio.update(overrides)
    return portfolio


def test_summarize_totals_across_workstreams():
    summary = summarize_portfolio(_portfolio())
    assert isinstance(summary, PortfolioSummary)
    assert summary.backlog_items == 50
    assert summary.submitted == 38
    assert summary.accepted == 32
    assert summary.merged_without_repair == 28
    assert summary.exception_count == 2
    assert summary.spend == 150000.0
    assert summary.budget == 250000.0


def test_summarize_merged_rate_and_budget_math():
    summary = summarize_portfolio(_portfolio())
    assert summary.merged_rate == pytest.approx(87.5)
    assert summary.remaining_budget == pytest.approx(100000.0)
    assert summary.budget_used_pct == pytest.approx(60.0)


def test_summarize_sorts_workstreams_and_exceptions():
    summary = summarize_portfolio(_portfolio())
    assert [row.name for row in summary.workstreams] == ["auth", "payments"]
    assert [row.id for row in summary.exceptions] == ["EX-1", "EX-2"]
    assert summary.open_exceptions == 1


def test_summarize_skips_non_mapping_entries():
    summary = summarize_portfolio(
        {"workstreams": ["nope", 3, None, {"name": "ok"}], "exceptions": [1, "x"]}
    )
    assert [row.name for row in summary.workstreams] == ["ok"]
    assert summary.exceptions == ()
    assert summary.accepted == 0


def test_summarize_clamps_invalid_and_negative_numbers():
    summary = summarize_portfolio(
        {
            "budget": -5,
            "workstreams": [
                {
                    "name": "  ",
                    "backlog_items": -3,
                    "submitted": "many",
                    "accepted": True,
                    "merged_without_repair": 2.5,
                    "exceptions": None,
                    "spend": float("nan"),
                }
            ],
        }
    )
    row = summary.workstreams[0]
    assert row.name == "unnamed workstream"
    assert row.backlog_items == 0
    assert row.submitted == 0
    assert row.accepted == 0
    assert row.merged_without_repair == 0
    assert row.exceptions == 0
    assert row.spend == 0.0
    assert summary.budget == 0.0
    assert summary.budget_used_pct is None


def test_summarize_without_budget_reports_none():
    summary = summarize_portfolio({"workstreams": []})
    assert summary.budget is None
    assert summary.remaining_budget is None
    assert summary.budget_used_pct is None
    assert summary.merged_rate == 0.0


def test_summarize_rejects_non_mapping():
    with pytest.raises(TypeError):
        summarize_portfolio([("name", "x")])  # type: ignore[arg-type]


def test_merged_rate_is_clamped_to_100():
    summary = summarize_portfolio(
        {"workstreams": [{"name": "a", "accepted": 2, "merged_without_repair": 5}]}
    )
    assert summary.merged_rate == 100.0


def test_render_is_self_contained_html():
    page = render_campaign_portfolio_html(_portfolio())
    assert page.startswith("<!DOCTYPE html>")
    assert page.rstrip().endswith("</html>")
    assert "<style>" in page
    assert "<script" not in page
    assert "http://" not in page and "https://" not in page
    assert 'charset="utf-8"' in page


def test_render_shows_headline_metrics():
    page = render_campaign_portfolio_html(_portfolio())
    assert "Q3 modernization" in page
    assert "2 workstreams" in page
    assert "Backlog items" in page
    assert ">50<" in page
    assert ">38<" in page
    assert ">32<" in page
    assert "87.5%" in page
    assert "USD 150,000" in page
    assert "USD 100,000 remaining" in page
    assert "60.0% of budget used" in page


def test_render_lists_workstreams_and_exceptions():
    page = render_campaign_portfolio_html(_portfolio())
    assert "team-payments" in page
    assert "team-auth" in page
    assert "EX-1" in page and "EX-2" in page
    assert "legacy token format" in page
    assert 'class="sev sev-high"' in page
    assert "1 open" in page


def test_render_escapes_untrusted_text():
    page = render_campaign_portfolio_html(
        {
            "campaign": "<script>alert(1)</script>",
            "workstreams": [{"name": "<b>x</b>", "owner": 'a"b'}],
            "exceptions": [{"id": "<i>", "summary": "&amp;", "severity": "high"}],
        }
    )
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "&lt;b&gt;x&lt;/b&gt;" in page
    assert "a&quot;b" in page
    assert "&lt;i&gt;" in page


def test_render_empty_portfolio_uses_placeholders():
    page = render_campaign_portfolio_html({})
    assert "0 workstreams" in page
    assert "No workstreams reported." in page
    assert "No exceptions recorded." in page
    assert "no budget set" in page
    assert "0.0%" in page


def test_render_single_workstream_uses_singular_label():
    page = render_campaign_portfolio_html({"workstreams": [{"name": "only"}]})
    assert "1 workstream" in page
    assert "1 workstreams" not in page


def test_render_custom_title_and_currency():
    page = render_campaign_portfolio_html(
        _portfolio(currency="EUR"), title="  Board view  "
    )
    assert "<h1>Board view</h1>" in page
    assert "EUR 150,000" in page


def test_render_blank_title_falls_back_to_default():
    page = render_campaign_portfolio_html({}, title="   ")
    assert "<h1>Modernization campaign portfolio</h1>" in page


def test_render_is_deterministic():
    first = render_campaign_portfolio_html(_portfolio())
    second = render_campaign_portfolio_html(_portfolio())
    assert first == second


def test_render_rejects_bad_arguments():
    with pytest.raises(TypeError):
        render_campaign_portfolio_html("nope")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        render_campaign_portfolio_html({}, title=3)  # type: ignore[arg-type]


def test_render_unknown_severity_and_status_default():
    page = render_campaign_portfolio_html(
        {"exceptions": [{"id": "EX-9", "severity": "urgent", "status": "weird"}]}
    )
    assert 'class="sev sev-medium"' in page
    assert "MEDIUM" in page
    assert "(open)" in page


def test_render_rate_colour_classes():
    page = render_campaign_portfolio_html(
        {
            "workstreams": [
                {"name": "a", "accepted": 10, "merged_without_repair": 10},
                {"name": "b", "accepted": 10, "merged_without_repair": 8},
                {"name": "c", "accepted": 10, "merged_without_repair": 1},
            ]
        }
    )
    assert 'class="good">100.0%' in page
    assert 'class="warn">80.0%' in page
    assert 'class="bad">10.0%' in page
