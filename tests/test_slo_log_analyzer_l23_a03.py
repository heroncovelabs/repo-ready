"""Tests for the sliding-window SLO aggregator and the JSONL log analyzer."""

from __future__ import annotations

import json

import pytest

from repo_ready.slo_log_analyzer_l23_a03 import (
    PAGE,
    TICKET,
    SloLogAnalyzer,
    build_digest,
    evaluate_alerts,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_a03 import (
    WINDOWS,
    SlidingWindowAggregator,
    WindowStats,
    burn_rate,
    nearest_rank,
)


def _line(ts: float, service: str = "api", route: str = "/x", latency: float = 10, status: int = 200) -> str:
    return json.dumps(
        {"timestamp": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    )


def _stats(name: str, requests: int, burn: float) -> WindowStats:
    return WindowStats(name, WINDOWS[name], 0.0, requests, 0, None, None, None, burn)


# --- nearest-rank percentiles and burn rate -------------------------------------


def test_nearest_rank_exact_values_on_ten_items():
    values = [float(v) for v in range(1, 11)]
    assert nearest_rank(values, 50) == 5.0
    assert nearest_rank(values, 95) == 10.0
    assert nearest_rank(values, 99) == 10.0
    assert nearest_rank(values, 10) == 1.0


def test_nearest_rank_empty_returns_none_and_bad_percentile_raises():
    assert nearest_rank([], 50) is None
    with pytest.raises(ValueError):
        nearest_rank([1.0], 0)
    with pytest.raises(ValueError):
        nearest_rank([1.0], 101)
    with pytest.raises(ValueError):
        nearest_rank([1.0], True)


def test_burn_rate_values_and_zero_traffic():
    assert burn_rate(20, 1000, 0.999) == pytest.approx(20.0)
    assert burn_rate(0, 1000, 0.999) == 0.0
    assert burn_rate(0, 0, 0.999) == 0.0


def test_burn_rate_rejects_bad_inputs():
    with pytest.raises(ValueError):
        burn_rate(-1, 10, 0.999)
    with pytest.raises(ValueError):
        burn_rate(11, 10, 0.999)
    with pytest.raises(ValueError):
        burn_rate(1, 10, 1.0)
    with pytest.raises(ValueError):
        burn_rate(1, 10, 0.0)


# --- sliding windows ------------------------------------------------------------


def test_window_stats_exact_values():
    agg = SlidingWindowAggregator(0.999)
    agg.add(1000, 10, False)
    agg.add(1100, 30, True)
    agg.add(1200, 20, False)
    stats = agg.window("5m")
    assert stats.requests == 3
    assert stats.errors == 1
    assert stats.p50_ms == 20
    assert stats.p95_ms == 30
    assert stats.p99_ms == 30
    assert stats.burn_rate == pytest.approx((1 / 3) / 0.001)


def test_window_is_half_open_at_start():
    agg = SlidingWindowAggregator(0.999)
    agg.add(900, 5, False)  # exactly end - 300: excluded from the 5m window
    agg.add(1200, 7, False)  # exactly end: included
    stats = agg.window("5m", end=1200)
    assert stats.requests == 1
    assert stats.p50_ms == 7


def test_out_of_order_within_lateness_is_kept_and_beyond_is_dropped():
    agg = SlidingWindowAggregator(0.999, lateness_seconds=60)
    assert agg.add(1000, 10, False)
    assert agg.add(980, 10, False)  # 20s late: kept
    assert not agg.add(900, 10, False)  # 100s late: dropped
    assert agg.late_dropped == 1
    assert agg.window("1h", end=1000).requests == 2


def test_zero_lateness_drops_any_older_event():
    agg = SlidingWindowAggregator(0.999)
    agg.add(1000, 10, False)
    assert not agg.add(999.5, 10, False)
    assert agg.add(1000, 11, False)  # equal timestamp is not late
    assert agg.window("5m").requests == 2


def test_zero_traffic_window_has_no_division_error():
    agg = SlidingWindowAggregator(0.999)
    stats = agg.window("5m", end=1000)
    assert stats.requests == 0
    assert stats.errors == 0
    assert stats.p50_ms is None
    assert stats.p95_ms is None
    assert stats.p99_ms is None
    assert stats.burn_rate == 0.0


def test_window_without_observations_or_end_raises():
    with pytest.raises(ValueError):
        SlidingWindowAggregator(0.999).window("5m")


def test_aggregator_rejects_malformed_inputs():
    agg = SlidingWindowAggregator(0.999)
    with pytest.raises(ValueError):
        agg.add(1000, -1, False)
    with pytest.raises(ValueError):
        agg.add(1000, 1, 1)
    with pytest.raises(ValueError):
        agg.add(float("nan"), 1, False)
    with pytest.raises(ValueError):
        agg.window("2h", end=1000)
    with pytest.raises(ValueError):
        SlidingWindowAggregator(1.0)
    with pytest.raises(ValueError):
        SlidingWindowAggregator(0.999, lateness_seconds=-1)


# --- JSONL ingestion ------------------------------------------------------------


def test_malformed_lines_are_counted_with_reasons_and_do_not_crash():
    analyzer = SloLogAnalyzer(0.999)
    analyzer.ingest(
        [
            _line(1000),
            "not json",
            "[1, 2]",
            "",
            json.dumps({"timestamp": 1000, "route": "/x", "latency_ms": 1, "status": 200}),
            json.dumps({"timestamp": 1000, "service": "api", "route": "/x", "latency_ms": -1, "status": 200}),
            json.dumps({"timestamp": 1000, "service": "api", "route": "/x", "latency_ms": 1, "status": True}),
        ]
    )
    assert analyzer.accepted == 1
    assert [m.line_number for m in analyzer.malformed] == [2, 3, 4, 5, 6, 7]
    assert analyzer.malformed[0].reason.startswith("invalid JSON")
    assert analyzer.malformed[1].reason == "record must be a JSON object"
    assert analyzer.malformed[2].reason == "blank line"
    assert analyzer.malformed[3].reason == "service must be a non-empty string"
    assert analyzer.malformed[4].reason == "latency_ms must be a finite number >= 0"
    assert analyzer.malformed[5].reason == "status must be an integer"


def test_records_group_per_service_and_route():
    analyzer = SloLogAnalyzer(0.999)
    analyzer.ingest([_line(1000, "api", "/b"), _line(1001, "api", "/a"), _line(1002, "web", "/a")])
    assert analyzer.keys() == [("api", "/a"), ("api", "/b"), ("web", "/a")]
    assert analyzer.aggregator("api", "/a").window("5m").requests == 1


def test_ingest_strips_line_endings():
    analyzer = SloLogAnalyzer(0.999)
    analyzer.ingest([_line(1000) + "\n", _line(1001) + "\r\n"])
    assert analyzer.accepted == 2
    assert analyzer.malformed == []


# --- alerts ---------------------------------------------------------------------


def test_page_fires_when_5m_and_1h_burn_high():
    analyzer = SloLogAnalyzer(0.999)
    # 1000 requests over 250 s, 20 errors: burn 20 in every window.
    analyzer.ingest(
        _line(1_000_000 + i // 4, status=500 if i % 50 == 0 else 200) for i in range(1000)
    )
    digest = build_digest(analyzer)
    assert len(digest.alerts) == 1
    alert = digest.alerts[0]
    assert alert.severity == PAGE
    assert alert.windows == ("5m", "1h")
    assert alert.burn_rates[0] == pytest.approx(20.0)


def test_ticket_fires_when_only_slow_windows_burn():
    analyzer = SloLogAnalyzer(0.999)
    # 10 errors per 1000 requests: burn 10 is above 6 but below the page rate 14.4.
    analyzer.ingest(
        _line(1_000_000 + i // 4, status=500 if i % 100 == 0 else 200) for i in range(1000)
    )
    alerts = build_digest(analyzer).alerts
    assert [a.severity for a in alerts] == [TICKET]
    assert alerts[0].windows == ("1h", "6h")


def test_no_alert_without_errors():
    analyzer = SloLogAnalyzer(0.999)
    analyzer.ingest(_line(1_000_000 + i // 4) for i in range(1000))
    assert build_digest(analyzer).alerts == []


def _windows(burns: dict[str, tuple[int, float]]) -> dict[tuple[str, str], dict[str, WindowStats]]:
    stats = {name: _stats(name, *burns.get(name, (0, 0.0))) for name in WINDOWS}
    return {("api", "/x"): stats}


def test_page_threshold_is_inclusive_on_both_short_windows():
    assert evaluate_alerts(_windows({"5m": (100, 14.4), "1h": (100, 14.4)}))[0].severity == PAGE
    assert evaluate_alerts(_windows({"5m": (100, 14.39), "1h": (100, 20.0), "6h": (100, 20.0)}))[0].severity == TICKET


def test_ticket_threshold_is_inclusive_and_needs_6h():
    alerts = evaluate_alerts(_windows({"1h": (100, 6.0), "6h": (100, 6.0)}))
    assert [a.severity for a in alerts] == [TICKET]
    assert evaluate_alerts(_windows({"1h": (100, 6.0), "6h": (100, 5.99)})) == []


def test_idle_windows_never_alert():
    assert evaluate_alerts(_windows({"5m": (0, 0.0), "1h": (0, 0.0), "6h": (0, 0.0)})) == []


# --- deterministic digests -------------------------------------------------------


def _digest_inputs() -> list[str]:
    lines = [_line(1_000_000 + i // 4, route="/a", status=500 if i % 100 == 0 else 200) for i in range(400)]
    lines.append("garbage")
    lines.append(_line(999_000, route="/late"))
    return lines


def test_digest_output_is_identical_for_identical_input():
    first = SloLogAnalyzer(0.999, lateness_seconds=10)
    second = SloLogAnalyzer(0.999, lateness_seconds=10)
    first.ingest(_digest_inputs())
    second.ingest(_digest_inputs())
    md_one = render_markdown(build_digest(first))
    md_two = render_markdown(build_digest(second))
    assert md_one == md_two
    assert render_json(build_digest(first)) == render_json(build_digest(second))


def test_markdown_digest_reports_counts_and_malformed_lines():
    analyzer = SloLogAnalyzer(0.999, lateness_seconds=10)
    analyzer.ingest(_digest_inputs())
    text = render_markdown(build_digest(analyzer))
    assert text.startswith("# SLO incident digest\n")
    assert "- Malformed lines: 1" in text
    assert "- line 401: invalid JSON" in text
    assert "| api | /a | ticket | 1h+6h |" in text


def test_json_digest_is_valid_and_sorted():
    analyzer = SloLogAnalyzer(0.999)
    analyzer.ingest([_line(1000, route="/b"), _line(1001, route="/a")])
    payload = json.loads(render_json(build_digest(analyzer)))
    assert payload["malformed_count"] == 0
    assert [s["route"] for s in payload["services"]] == ["/a", "/b"]
    assert payload["alerts"] == []
