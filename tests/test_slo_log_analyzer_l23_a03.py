"""Tests for the SLO window aggregator and JSONL log analyzer."""

from __future__ import annotations

import json

import pytest

from repo_ready.slo_log_analyzer_l23_a03 import (
    PAGE,
    TICKET,
    SloLogAnalyzer,
    build_digest,
    evaluate_alerts,
)
from repo_ready.slo_windows_l23_a03 import (
    SlidingWindowAggregator,
    nearest_rank,
)


def _line(ts, service="api", route="/x", latency=10.0, status=200):
    return json.dumps(
        {"timestamp": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    )


# ---- nearest rank -------------------------------------------------------

def test_nearest_rank_exact_values():
    values = [1.0, 2.0, 3.0, 4.0]
    assert nearest_rank(values, 50) == 2.0
    assert nearest_rank(values, 95) == 4.0
    assert nearest_rank(values, 25) == 1.0


def test_nearest_rank_empty_and_bad_percentile():
    assert nearest_rank([], 50) is None
    with pytest.raises(ValueError):
        nearest_rank([1.0], 0)
    with pytest.raises(ValueError):
        nearest_rank([1.0], 101)


# ---- window aggregation -------------------------------------------------

def test_window_counts_and_percentiles():
    agg = SlidingWindowAggregator(slo_target=0.99)
    for i in range(1, 101):
        agg.observe(1000.0, float(i), i <= 2)
    stats = agg.window("5m")
    assert stats.requests == 100
    assert stats.errors == 2
    assert stats.p50_ms == 50.0
    assert stats.p95_ms == 95.0
    assert stats.p99_ms == 99.0
    assert stats.error_ratio == pytest.approx(0.02)
    assert stats.burn_rate == pytest.approx(2.0)


def test_window_excludes_old_observations():
    agg = SlidingWindowAggregator()
    agg.observe(0.0, 5.0, False)
    agg.observe(1000.0, 5.0, False)
    stats = agg.window("5m")
    assert stats.requests == 1
    assert agg.window("6h").requests == 2


def test_zero_traffic_window_has_no_division_error():
    agg = SlidingWindowAggregator()
    stats = agg.window("1h", now=500.0)
    assert stats.requests == 0
    assert stats.p50_ms is None
    assert stats.burn_rate == 0.0
    assert stats.error_ratio == 0.0


def test_out_of_order_within_lateness_is_kept():
    agg = SlidingWindowAggregator(lateness_seconds=60.0)
    assert agg.observe(1000.0, 1.0, False)
    assert agg.observe(950.0, 2.0, True)
    assert agg.late_dropped == 0
    stats = agg.window("5m")
    assert stats.requests == 2
    assert stats.errors == 1


def test_out_of_order_beyond_lateness_is_dropped():
    agg = SlidingWindowAggregator(lateness_seconds=60.0)
    agg.observe(1000.0, 1.0, False)
    assert agg.observe(939.0, 2.0, True) is False
    assert agg.late_dropped == 1
    assert agg.window("5m").requests == 1


def test_aggregator_rejects_invalid_input():
    agg = SlidingWindowAggregator()
    with pytest.raises(ValueError):
        agg.observe(float("nan"), 1.0, False)
    with pytest.raises(ValueError):
        agg.observe(1.0, -1.0, False)
    with pytest.raises(ValueError):
        SlidingWindowAggregator(slo_target=1.0)
    with pytest.raises(ValueError):
        SlidingWindowAggregator(lateness_seconds=-1)
    with pytest.raises(KeyError):
        agg.window("7d")


# ---- alert thresholds ---------------------------------------------------

def _stats(rates):
    agg = SlidingWindowAggregator(slo_target=0.99)
    result = {}
    for name in ("5m", "1h", "6h"):
        s = agg.window(name, now=0.0)
        result[name] = s.__class__(
            name=name, end=0.0, size_seconds=s.size_seconds, requests=1, errors=0,
            p50_ms=None, p95_ms=None, p99_ms=None, error_ratio=0.0, burn_rate=rates[name],
        )
    return result


def test_page_on_fast_burn():
    alert = evaluate_alerts(_stats({"5m": 14.4, "1h": 14.4, "6h": 0.0}), "api", "/x")
    assert alert is not None
    assert alert.severity == PAGE
    assert alert.rule == "fast_burn"


def test_page_on_slow_burn_at_threshold():
    alert = evaluate_alerts(_stats({"5m": 0.0, "1h": 6.0, "6h": 6.0}))
    assert alert.severity == PAGE
    assert alert.rule == "slow_burn"


def test_ticket_on_sustained_burn():
    alert = evaluate_alerts(_stats({"5m": 0.0, "1h": 1.0, "6h": 1.0}))
    assert alert.severity == TICKET
    assert alert.rule == "sustained_burn"


def test_no_alert_just_below_thresholds():
    assert evaluate_alerts(_stats({"5m": 14.4, "1h": 5.9, "6h": 0.5})) is None
    assert evaluate_alerts(_stats({"5m": 99.0, "1h": 0.99, "6h": 99.0})) is None


# ---- analyzer ingestion -------------------------------------------------

def test_analyzer_groups_per_service_and_route():
    analyzer = SloLogAnalyzer()
    lines = [
        _line(100.0, "api", "/a"),
        _line(101.0, "api", "/b"),
        _line(102.0, "web", "/a"),
    ]
    assert analyzer.ingest_lines(lines) == 3
    assert sorted(analyzer.groups) == [("api", "/a"), ("api", "/b"), ("web", "/a")]


def test_malformed_lines_are_counted_not_fatal():
    analyzer = SloLogAnalyzer()
    lines = [
        _line(100.0),
        "not json",
        "[1, 2]",
        json.dumps({"timestamp": 1.0, "service": "", "route": "/x", "latency_ms": 1, "status": 200}),
        json.dumps({"timestamp": 1.0, "service": "api", "route": "/x", "latency_ms": -1, "status": 200}),
        json.dumps({"timestamp": 1.0, "service": "api", "route": "/x", "latency_ms": 1, "status": "200"}),
        "",
        _line(101.0),
    ]
    assert analyzer.ingest_lines(lines) == 2
    assert [m.line_number for m in analyzer.malformed] == [2, 3, 4, 5, 6]
    assert analyzer.blank_lines == 1


def test_server_errors_count_as_errors():
    analyzer = SloLogAnalyzer(slo_target=0.99)
    analyzer.ingest_lines([_line(100.0, status=500), _line(101.0, status=503), _line(102.0, status=404)])
    stats = analyzer.snapshot(now=102.0)["api//x"]["5m"]
    assert stats.requests == 3
    assert stats.errors == 2


def test_evaluate_orders_pages_before_tickets():
    analyzer = SloLogAnalyzer(slo_target=0.99)
    # "web" route: every request fails -> burn rate 100 in all windows -> page.
    # "api" route: 2% errors -> burn rate 2 (>= 1.0 ticket, < 6.0 page) -> ticket.
    analyzer.ingest_lines([_line(100.0, "web", "/a", status=500)])
    analyzer.ingest_lines([_line(100.0, "api", "/b", status=500 if i < 2 else 200) for i in range(100)])
    alerts = analyzer.evaluate(now=100.0)
    assert [(a.service, a.route, a.severity) for a in alerts] == [
        ("web", "/a", PAGE),
        ("api", "/b", TICKET),
    ]


# ---- deterministic digest -----------------------------------------------

def test_digest_is_deterministic_and_lists_alerts():
    def run():
        analyzer = SloLogAnalyzer(slo_target=0.99)
        analyzer.ingest_lines([_line(100.0, "web", "/a", status=500)])
        analyzer.ingest_lines(["bogus"])
        return analyzer

    first = build_digest(run(), now=100.0, fmt="markdown")
    second = build_digest(run(), now=100.0, fmt="markdown")
    assert first == second
    assert "web" in first and "page" in first.lower()

    as_json = json.loads(build_digest(run(), now=100.0, fmt="json"))
    assert as_json["malformed"] == 1
    assert as_json["alerts"][0]["severity"] == PAGE


def test_digest_rejects_unknown_format():
    with pytest.raises(ValueError):
        build_digest(SloLogAnalyzer(), now=0.0, fmt="xml")
