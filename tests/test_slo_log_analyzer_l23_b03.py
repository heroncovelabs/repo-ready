import json

import pytest

from repo_ready.slo_log_analyzer_l23_b03 import (
    AlertRule,
    LogAnalyzer,
    digest_json,
    digest_markdown,
    evaluate_alerts,
)
from repo_ready.slo_windows_l23_b03 import (
    LatencyWindowTracker,
    WindowSummary,
    burn_rate,
    nearest_rank,
)


def _event(service="api", route="/a", ts=1000.0, latency=10.0, status=200):
    return json.dumps(
        {
            "service": service,
            "route": route,
            "timestamp": ts,
            "latency_ms": latency,
            "status": status,
        }
    )


def _summary(window, burn):
    return WindowSummary(window, 10, 1, 1.0, 1.0, 1.0, 0.1, burn)


# --- nearest-rank percentiles and burn rate ---------------------------------


def test_nearest_rank_exact_values_for_ten_samples():
    values = list(range(1, 11))
    assert nearest_rank(values, 50) == 5
    assert nearest_rank(values, 95) == 10
    assert nearest_rank(values, 99) == 10
    assert nearest_rank(values, 10) == 1


def test_nearest_rank_single_value_and_unsorted_input():
    assert nearest_rank([42.0], 99) == 42.0
    assert nearest_rank([9, 1, 5], 50) == 5


def test_nearest_rank_rejects_bad_input():
    with pytest.raises(ValueError):
        nearest_rank([], 50)
    with pytest.raises(ValueError):
        nearest_rank([1], 0)
    with pytest.raises(ValueError):
        nearest_rank([1], 101)
    with pytest.raises(TypeError):
        nearest_rank([1], True)


def test_burn_rate_thresholds_exact():
    assert burn_rate(1, 100, 0.99) == pytest.approx(1.0)
    assert burn_rate(10, 100, 0.99) == pytest.approx(10.0)
    assert burn_rate(0, 100, 0.99) == 0.0


def test_burn_rate_zero_traffic_is_zero_not_division_error():
    assert burn_rate(0, 0, 0.999) == 0.0


def test_burn_rate_rejects_bad_input():
    with pytest.raises(ValueError):
        burn_rate(1, 0, 0.99)
    with pytest.raises(ValueError):
        burn_rate(-1, 5, 0.99)
    with pytest.raises(ValueError):
        burn_rate(1, 5, 1.0)
    with pytest.raises(ValueError):
        burn_rate(1, 5, 0.0)


# --- sliding windows ---------------------------------------------------------


def test_window_bounds_are_half_open():
    tracker = LatencyWindowTracker()
    tracker.add(0, 5, False)
    tracker.add(300, 7, True)
    summary = tracker.summarize("5m", 0.99, now=300)
    # (0, 300] excludes the sample at exactly 0.
    assert summary.count == 1
    assert summary.errors == 1
    assert summary.p50_ms == 7
    assert summary.error_rate == 1.0
    assert summary.burn_rate == pytest.approx(100.0)


def test_window_summary_percentiles_and_error_rate():
    tracker = LatencyWindowTracker()
    for i in range(1, 11):
        tracker.add(1000 + i, float(i), i == 10)
    summary = tracker.summarize("1h", 0.9)
    assert summary.count == 10
    assert summary.errors == 1
    assert summary.p50_ms == 5.0
    assert summary.p95_ms == 10.0
    assert summary.p99_ms == 10.0
    assert summary.error_rate == pytest.approx(0.1)
    assert summary.burn_rate == pytest.approx(1.0)


def test_zero_traffic_window_has_no_percentiles():
    tracker = LatencyWindowTracker()
    summary = tracker.summarize("6h", 0.999)
    assert summary.count == 0
    assert summary.errors == 0
    assert summary.p50_ms is None
    assert summary.p95_ms is None
    assert summary.p99_ms is None
    assert summary.error_rate == 0.0
    assert summary.burn_rate == 0.0


def test_unknown_window_and_bad_target_rejected():
    tracker = LatencyWindowTracker()
    with pytest.raises(ValueError):
        tracker.summarize("2h", 0.99)
    with pytest.raises(ValueError):
        tracker.summarize("5m", 1.5)


def test_tracker_rejects_malformed_samples():
    tracker = LatencyWindowTracker()
    with pytest.raises(ValueError):
        tracker.add(float("nan"), 1.0, False)
    with pytest.raises(ValueError):
        tracker.add(1.0, -1.0, False)
    with pytest.raises(TypeError):
        tracker.add(1.0, 1.0, 1)
    with pytest.raises(ValueError):
        LatencyWindowTracker(lateness_seconds=-1)


# --- out-of-order events -----------------------------------------------------


def test_out_of_order_within_lateness_is_kept():
    tracker = LatencyWindowTracker(lateness_seconds=200)
    assert tracker.add(1000, 1.0, False)
    assert tracker.add(1100, 2.0, False)
    assert tracker.add(950, 3.0, True)  # 950 >= 1100 - 200
    assert tracker.accepted == 3
    assert tracker.late_dropped == 0
    summary = tracker.summarize("5m", 0.99)
    assert summary.count == 3
    assert summary.errors == 1
    assert tracker.watermark == 1100


def test_event_beyond_lateness_horizon_is_dropped():
    tracker = LatencyWindowTracker(lateness_seconds=100)
    tracker.add(1000, 1.0, False)
    tracker.add(1100, 1.0, False)
    assert tracker.add(999, 1.0, True) is False  # 999 < 1100 - 100
    assert tracker.late_dropped == 1
    assert tracker.accepted == 2
    assert tracker.summarize("5m", 0.99).errors == 0


# --- alerts ------------------------------------------------------------------


def test_page_alert_fires_at_exact_threshold():
    summaries = {
        "5m": _summary("5m", 14.4),
        "1h": _summary("1h", 14.4),
        "6h": _summary("6h", 0.0),
    }
    alerts = evaluate_alerts(summaries, "api", "/a")
    assert [a.severity for a in alerts] == ["page"]
    assert alerts[0].windows == ("5m", "1h")
    assert alerts[0].burn_rates == (14.4, 14.4)


def test_ticket_only_when_short_window_below_page_threshold():
    summaries = {
        "5m": _summary("5m", 1.0),
        "1h": _summary("1h", 7.0),
        "6h": _summary("6h", 7.0),
    }
    alerts = evaluate_alerts(summaries, "api", "/a")
    assert [a.severity for a in alerts] == ["ticket"]
    assert alerts[0].threshold == 6.0


def test_no_alert_when_one_window_is_below_threshold():
    summaries = {
        "5m": _summary("5m", 100.0),
        "1h": _summary("1h", 5.9),
        "6h": _summary("6h", 100.0),
    }
    assert evaluate_alerts(summaries, "api", "/a") == []


def test_alert_rule_dataclass_is_frozen():
    rule = AlertRule("page", ("5m", "1h"), 14.4)
    with pytest.raises(AttributeError):
        rule.threshold = 1.0  # type: ignore[misc]


# --- analyzer ingestion ------------------------------------------------------


def test_malformed_lines_counted_without_crashing():
    lines = [
        _event(),
        "not json",
        "[1, 2]",
        json.dumps({"route": "/a", "timestamp": 1, "latency_ms": 1, "status": 200}),
        _event(ts=True),
        _event(status="500"),
        _event(latency=-1),
        '{"service": "api", "route": "/a", "timestamp": NaN, "latency_ms": 1, "status": 200}',
        "",
        "   ",
    ]
    analyzer = LogAnalyzer(slo_target=0.99)
    analyzer.ingest_lines(lines)
    report = analyzer.report()
    assert report.lines_read == 10
    assert report.accepted == 1
    assert report.malformed_count == 7
    assert [m.line_number for m in report.malformed] == [2, 3, 4, 5, 6, 7, 8]
    assert report.groups[0].windows["5m"].count == 1


def test_groups_per_service_and_route_sorted():
    analyzer = LogAnalyzer(slo_target=0.99)
    analyzer.ingest_lines(
        [
            _event(service="web", route="/z", ts=1000),
            _event(service="api", route="/b", ts=1000),
            _event(service="api", route="/a", ts=1000),
        ]
    )
    report = analyzer.report()
    assert [(g.service, g.route) for g in report.groups] == [
        ("api", "/a"),
        ("api", "/b"),
        ("web", "/z"),
    ]


def test_error_status_counts_only_5xx():
    analyzer = LogAnalyzer(slo_target=0.99)
    analyzer.ingest_lines(
        [_event(status=499, ts=1000), _event(status=500, ts=1001), _event(status=503, ts=1002)]
    )
    window = analyzer.report().groups[0].windows["5m"]
    assert window.count == 3
    assert window.errors == 2


def test_late_events_in_analyzer_are_counted():
    analyzer = LogAnalyzer(slo_target=0.99, lateness_seconds=10)
    analyzer.ingest_lines(
        [
            _event(ts=100),
            _event(ts=200),
            _event(ts=150),
            _event(ts=195),
        ]
    )
    report = analyzer.report()
    assert report.late_dropped == 1
    assert report.accepted == 3


def test_empty_input_gives_empty_report_and_digest():
    analyzer = LogAnalyzer()
    report = analyzer.report()
    assert report.groups == []
    assert report.lines_read == 0
    assert "No traffic recorded." in digest_markdown(report)
    assert json.loads(digest_json(report))["groups"] == []


def test_analyzer_rejects_bad_target():
    with pytest.raises(ValueError):
        LogAnalyzer(slo_target=1.0)
    with pytest.raises(TypeError):
        LogAnalyzer(slo_target="0.99")


# --- alerts end to end and digests -------------------------------------------


def _outage_and_healthy_lines():
    lines = [_event(service="api", route="/pay", ts=1000 + i, status=500) for i in range(100)]
    lines += [_event(service="web", route="/home", ts=1000 + i, status=200) for i in range(100)]
    return lines


def test_end_to_end_page_and_ticket_alerts():
    analyzer = LogAnalyzer(slo_target=0.999)
    analyzer.ingest_lines(_outage_and_healthy_lines())
    report = analyzer.report()
    outage, healthy = report.groups
    assert outage.windows["5m"].burn_rate == pytest.approx(1000.0)
    assert outage.windows["5m"].error_rate == 1.0
    assert [a.severity for a in outage.alerts] == ["page", "ticket"]
    assert healthy.windows["1h"].burn_rate == 0.0
    assert healthy.alerts == []


def test_digests_are_deterministic_and_contain_alerts():
    first = LogAnalyzer(slo_target=0.999)
    first.ingest_lines(_outage_and_healthy_lines())
    second = LogAnalyzer(slo_target=0.999)
    second.ingest_lines(_outage_and_healthy_lines())

    md = digest_markdown(first.report())
    assert md == digest_markdown(second.report())
    assert "| page | api | /pay |" in md
    assert "No alerts firing." not in md

    js = digest_json(first.report())
    assert js == digest_json(second.report())
    payload = json.loads(js)
    assert payload["lines_read"] == 200
    assert payload["groups"][0]["service"] == "api"
    assert payload["groups"][0]["windows"]["5m"]["count"] == 100
    assert payload["groups"][0]["alerts"][0]["severity"] == "page"


def test_healthy_digest_reports_no_alerts():
    analyzer = LogAnalyzer(slo_target=0.99)
    analyzer.ingest_lines([_event(ts=1000 + i) for i in range(5)])
    md = digest_markdown(analyzer.report())
    assert "No alerts firing." in md
    assert "## Malformed lines" not in md
