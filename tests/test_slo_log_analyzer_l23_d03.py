"""Tests for the sliding-window SLO aggregation and the JSONL log analyzer."""

from __future__ import annotations

import json

import pytest

from repo_ready.slo_log_analyzer_l23_d03 import (
    ALERT_RULES,
    LogAnalyzer,
    build_digest,
    evaluate_alerts,
    parse_record,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_d03 import (
    SlidingWindowSeries,
    burn_rate,
    error_budget,
    nearest_rank,
)

GOOD = {"timestamp": 10, "service": "api", "route": "/a", "latency_ms": 5, "status": 200}


def _line(**overrides: object) -> str:
    record = dict(GOOD)
    record.update(overrides)
    return json.dumps(record)


# --- nearest-rank percentiles and burn rate -------------------------------


def test_nearest_rank_exact_values_on_1_to_10() -> None:
    values = [float(v) for v in range(1, 11)]
    assert nearest_rank(values, 50) == 5.0
    assert nearest_rank(values, 95) == 10.0
    assert nearest_rank(values, 99) == 10.0
    assert nearest_rank(values, 10) == 1.0
    assert nearest_rank(values, 100) == 10.0


def test_nearest_rank_single_and_empty() -> None:
    assert nearest_rank([7.0], 99) == 7.0
    assert nearest_rank([], 50) is None


@pytest.mark.parametrize("bad", [0, -1, 100.5, float("nan")])
def test_nearest_rank_rejects_bad_percentile(bad: float) -> None:
    with pytest.raises(ValueError):
        nearest_rank([1.0], bad)


def test_error_budget_and_burn_rate_values() -> None:
    assert error_budget(0.99) == pytest.approx(0.01)
    # 1 error in 1000 requests against a 99.9% target burns the budget exactly once.
    assert burn_rate(1, 1000, 0.999) == pytest.approx(1.0)
    # 10 errors in 100 requests against 99% burns at 10x.
    assert burn_rate(10, 100, 0.99) == pytest.approx(10.0)


def test_burn_rate_zero_traffic_is_zero() -> None:
    assert burn_rate(0, 0, 0.999) == 0.0


@pytest.mark.parametrize("target", [0.0, 1.0, -0.5, 1.5, float("nan"), True])
def test_error_budget_rejects_bad_target(target: float) -> None:
    with pytest.raises(ValueError):
        error_budget(target)


def test_burn_rate_rejects_impossible_counts() -> None:
    with pytest.raises(ValueError):
        burn_rate(3, 2, 0.99)
    with pytest.raises(ValueError):
        burn_rate(-1, 2, 0.99)


# --- sliding windows --------------------------------------------------------


def test_window_percentiles_and_burn_rate() -> None:
    series = SlidingWindowSeries(slo_target=0.99)
    for i in range(1, 101):
        series.add(float(i - 1), float(i), False)
    summary = series.summary("5m")
    assert summary.count == 100
    assert summary.p50_ms == 50.0
    assert summary.p95_ms == 95.0
    assert summary.p99_ms == 99.0
    assert summary.burn_rate == 0.0


def test_window_error_rate_and_burn_rate() -> None:
    series = SlidingWindowSeries(slo_target=0.99)
    series.add(0.0, 1.0, True)
    series.add(1.0, 2.0, False)
    series.add(2.0, 3.0, True)
    series.add(3.0, 4.0, False)
    summary = series.summary("1h")
    assert summary.count == 4
    assert summary.error_count == 2
    assert summary.error_rate == pytest.approx(0.5)
    assert summary.burn_rate == pytest.approx(50.0)


def test_window_boundaries_are_half_open() -> None:
    series = SlidingWindowSeries()
    series.add(0.0, 1.0, False)
    series.add(300.0, 1.0, False)
    # 5m window ending at 300 covers (0, 300], so the event at 0 is excluded.
    assert series.summary("5m").count == 1
    assert series.summary("1h").count == 2


def test_old_events_are_pruned_from_every_window() -> None:
    series = SlidingWindowSeries()
    series.add(0.0, 1.0, True)
    series.add(30000.0, 1.0, False)
    assert series.summary("6h").count == 1
    assert series.summary("6h").error_count == 0


def test_zero_traffic_window_has_no_division_error() -> None:
    series = SlidingWindowSeries(slo_target=0.999)
    empty = series.summary("5m", now=1000.0)
    assert empty.count == 0
    assert empty.error_rate == 0.0
    assert empty.burn_rate == 0.0
    assert empty.p50_ms is None
    assert empty.p95_ms is None
    assert empty.p99_ms is None


def test_zero_traffic_window_after_quiet_period() -> None:
    series = SlidingWindowSeries()
    series.add(0.0, 5.0, True)
    later = series.summary("5m", now=10000.0)
    assert later.count == 0
    assert later.burn_rate == 0.0
    assert later.p99_ms is None


def test_out_of_order_within_lateness_is_accepted() -> None:
    series = SlidingWindowSeries(lateness_seconds=10.0)
    assert series.add(100.0, 1.0, False) is True
    assert series.add(95.0, 1.0, False) is True
    assert series.watermark == 100.0
    assert series.summary("5m").count == 2


def test_event_older_than_lateness_horizon_is_rejected() -> None:
    series = SlidingWindowSeries(lateness_seconds=10.0)
    series.add(100.0, 1.0, False)
    assert series.add(89.0, 1.0, True) is False
    assert series.late_count == 1
    assert series.accepted_count == 1
    summary = series.summary("5m")
    assert summary.count == 1
    assert summary.error_count == 0


def test_window_rejects_bad_inputs() -> None:
    series = SlidingWindowSeries()
    with pytest.raises(ValueError):
        series.summary("1d")
    with pytest.raises(ValueError):
        series.add(0.0, -1.0, False)
    with pytest.raises(ValueError):
        series.add(0.0, 1.0, "yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SlidingWindowSeries(lateness_seconds=-1.0)


# --- record parsing ----------------------------------------------------------


def test_parse_record_accepts_iso_timestamp_as_utc() -> None:
    record = dict(GOOD, timestamp="1970-01-01T00:00:10Z")
    assert parse_record(record) == ("api", "/a", 10.0, 5.0, False)


def test_parse_record_marks_5xx_as_error() -> None:
    assert parse_record(dict(GOOD, status=503))[4] is True
    assert parse_record(dict(GOOD, status=499))[4] is False


@pytest.mark.parametrize(
    "record",
    [
        [],
        {"service": "api", "route": "/a", "latency_ms": 1, "status": 200},
        dict(GOOD, service=""),
        dict(GOOD, route="   "),
        dict(GOOD, timestamp=True),
        dict(GOOD, timestamp="not a time"),
        dict(GOOD, latency_ms=-1),
        dict(GOOD, latency_ms="fast"),
        dict(GOOD, status=600),
        dict(GOOD, status=200.0),
    ],
)
def test_parse_record_rejects_invalid(record: object) -> None:
    with pytest.raises(ValueError):
        parse_record(record)


# --- streaming ingestion -------------------------------------------------------


def test_malformed_lines_are_counted_not_raised() -> None:
    analyzer = LogAnalyzer()
    lines = [
        "",
        "not json",
        _line(),
        "{}",
        "[]",
        _line(status=700),
        "NaN",
        _line(timestamp=10, latency_ms=-3),
    ]
    accepted = analyzer.ingest_lines(lines)
    assert accepted == 1
    assert analyzer.total_lines == 8
    assert analyzer.malformed_count == 6
    assert analyzer.malformed_lines == [2, 4, 5, 6, 7, 8]


def test_malformed_sample_list_is_capped() -> None:
    analyzer = LogAnalyzer()
    analyzer.ingest_lines(["bad"] * 25)
    assert analyzer.malformed_count == 25
    assert len(analyzer.malformed_lines) == 10


def test_records_grouped_per_service_and_route() -> None:
    analyzer = LogAnalyzer()
    analyzer.ingest_line(_line(service="api", route="/a"))
    analyzer.ingest_line(_line(service="api", route="/b"))
    analyzer.ingest_line(_line(service="web", route="/a"))
    analyzer.ingest_line(_line(service="api", route="/a", timestamp=20))
    assert sorted(analyzer.groups) == [("api", "/a"), ("api", "/b"), ("web", "/a")]
    assert analyzer.groups[("api", "/a")].summary("5m").count == 2
    assert analyzer.groups[("api", "/b")].summary("5m").count == 1


def test_analyzer_counts_late_events() -> None:
    analyzer = LogAnalyzer(lateness_seconds=0.0)
    analyzer.ingest_line(_line(timestamp=100))
    assert analyzer.ingest_line(_line(timestamp=50)) is False
    assert analyzer.late_count == 1
    assert analyzer.accepted_count == 1


def test_analyzer_rejects_negative_lateness() -> None:
    with pytest.raises(ValueError):
        LogAnalyzer(lateness_seconds=-5)


# --- alerts ------------------------------------------------------------------


def _errors_only_analyzer() -> LogAnalyzer:
    analyzer = LogAnalyzer(slo_target=0.99)
    for _ in range(10):
        analyzer.ingest_line(_line(timestamp=100, status=500))
    return analyzer


def test_page_alert_when_all_windows_burn_fast() -> None:
    analyzer = _errors_only_analyzer()
    windows = analyzer.groups[("api", "/a")].summaries(100.0)
    alert = evaluate_alerts(windows)
    assert alert["severity"] == "page"
    assert len(alert["fired"]) == len(ALERT_RULES)
    assert alert["fired"][0]["long_burn_rate"] == pytest.approx(100.0)


def test_ticket_alert_when_only_slow_burn_threshold_met() -> None:
    analyzer = LogAnalyzer(slo_target=0.99)
    # 2 errors out of 100 at t=1000 and t=19000, then one healthy request at 19200.
    for _ in range(2):
        analyzer.ingest_line(_line(timestamp=1000, status=500))
    for _ in range(98):
        analyzer.ingest_line(_line(timestamp=1000, status=200))
    for _ in range(2):
        analyzer.ingest_line(_line(timestamp=19000, status=500))
    for _ in range(98):
        analyzer.ingest_line(_line(timestamp=19000, status=200))
    analyzer.ingest_line(_line(timestamp=19200, status=200))
    alert = evaluate_alerts(analyzer.groups[("api", "/a")].summaries(19200.0))
    assert alert["severity"] == "ticket"
    assert [item["severity"] for item in alert["fired"]] == ["ticket"]
    # 1h and 5m windows both hold 2 errors in 101 requests: 2/101 / 0.01.
    assert alert["fired"][0]["short_burn_rate"] == pytest.approx(2 / 101 / 0.01)


def test_no_alert_for_healthy_traffic() -> None:
    analyzer = LogAnalyzer(slo_target=0.99)
    for ts in range(0, 200, 10):
        analyzer.ingest_line(_line(timestamp=ts, status=200))
    alert = evaluate_alerts(analyzer.groups[("api", "/a")].summaries(190.0))
    assert alert == {"severity": "none", "fired": []}


# --- digest determinism ------------------------------------------------------


def _sample_lines() -> list[str]:
    return [
        _line(timestamp=100, status=500, service="web", route="/x"),
        _line(timestamp=100, status=200, service="api", route="/a"),
        "garbage",
        _line(timestamp=105, status=200, service="api", route="/a", latency_ms=40),
        _line(timestamp=110, status=503, service="web", route="/x", latency_ms=90),
    ]


def test_digest_is_deterministic_across_runs() -> None:
    first = LogAnalyzer()
    first.ingest_lines(_sample_lines())
    second = LogAnalyzer()
    second.ingest_lines(_sample_lines())
    assert render_json(build_digest(first)) == render_json(build_digest(second))
    assert render_markdown(build_digest(first)) == render_markdown(build_digest(second))


def test_digest_contents_for_sample() -> None:
    analyzer = LogAnalyzer(slo_target=0.99)
    analyzer.ingest_lines(_sample_lines())
    digest = build_digest(analyzer)
    assert digest["lines"] == 5
    assert digest["accepted"] == 4
    assert digest["malformed"] == 1
    assert digest["malformed_lines"] == [3]
    assert digest["reference_time"] == 110.0
    assert [(g["service"], g["route"]) for g in digest["groups"]] == [
        ("api", "/a"),
        ("web", "/x"),
    ]
    web_5m = digest["groups"][1]["windows"]["5m"]
    assert web_5m["count"] == 2
    assert web_5m["error_count"] == 2
    # Latencies 5 and 90: nearest-rank p50 is rank ceil(0.5*2)=1, so 5.0.
    assert web_5m["p50_ms"] == 5.0
    assert web_5m["p95_ms"] == 90.0
    api_5m = digest["groups"][0]["windows"]["5m"]
    assert api_5m["error_count"] == 0
    assert api_5m["burn_rate"] == 0.0
    assert digest["overall_severity"] == "page"


def test_markdown_and_json_render_empty_digest() -> None:
    digest = build_digest(LogAnalyzer())
    assert digest["groups"] == []
    assert digest["reference_time"] is None
    assert digest["overall_severity"] == "none"
    assert "No traffic recorded." in render_markdown(digest)
    assert json.loads(render_json(digest)) == digest


def test_markdown_contains_group_table_rows() -> None:
    analyzer = LogAnalyzer(slo_target=0.99)
    analyzer.ingest_lines(_sample_lines())
    text = render_markdown(build_digest(analyzer))
    assert "# SLO incident digest" in text
    assert "| api | /a | none | 5m | 2 | 0 |" in text
    assert "| web | /x | page | 6h | 2 | 2 |" in text
