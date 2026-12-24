import json

import pytest

from repo_ready.slo_log_analyzer_l23_d03 import (
    PAGE,
    TICKET,
    SloLogAnalyzer,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_d03 import (
    WINDOWS,
    SlidingWindowAggregator,
    nearest_rank_percentile,
)


def line(ts=1000, status=200, latency=10.0, service="api", route="/x"):
    return json.dumps(
        {"service": service, "route": route, "ts": ts, "latency_ms": latency, "status": status}
    )


# ---------- nearest-rank percentiles ----------

def test_nearest_rank_ten_values():
    values = list(range(1, 11))
    assert nearest_rank_percentile(values, 50) == 5
    assert nearest_rank_percentile(values, 95) == 10
    assert nearest_rank_percentile(values, 99) == 10


def test_nearest_rank_hundred_values():
    values = list(range(1, 101))
    assert nearest_rank_percentile(values, 50) == 50
    assert nearest_rank_percentile(values, 95) == 95
    assert nearest_rank_percentile(values, 99) == 99


def test_nearest_rank_unsorted_and_single_value():
    assert nearest_rank_percentile([9.0, 1.0, 5.0], 50) == 5.0
    assert nearest_rank_percentile([7.5], 99) == 7.5


def test_nearest_rank_empty_returns_none():
    assert nearest_rank_percentile([], 50) is None


@pytest.mark.parametrize("percent", [0, -1, 100.5])
def test_nearest_rank_rejects_out_of_range_percent(percent):
    with pytest.raises(ValueError):
        nearest_rank_percentile([1, 2], percent)


def test_nearest_rank_rejects_non_finite_value():
    with pytest.raises(ValueError):
        nearest_rank_percentile([1.0, float("nan")], 50)


# ---------- sliding windows ----------

def test_windows_are_5m_1h_6h():
    assert WINDOWS == (("5m", 300), ("1h", 3600), ("6h", 21600))


def test_window_stats_exact_values():
    agg = SlidingWindowAggregator(slo_target=0.999)
    for i in range(100):
        agg.add(1000 + i, float(i + 1), i == 0)
    stats = agg.stats(300)
    assert stats.window == "5m"
    assert stats.total == 100
    assert stats.errors == 1
    assert stats.error_rate == pytest.approx(0.01)
    assert stats.p50_ms == 50.0
    assert stats.p95_ms == 95.0
    assert stats.p99_ms == 99.0
    assert stats.burn_rate == pytest.approx(10.0)


def test_window_excludes_old_events():
    agg = SlidingWindowAggregator()
    agg.add(0, 5.0, False)
    agg.add(1000, 5.0, False)
    # Window (700, 1000] excludes the event at 0.
    assert agg.stats(300).total == 1
    # Window (-1, 1000] includes the event at 0 as well.
    assert agg.stats(1001).total == 2


def test_zero_traffic_window_has_no_division_error():
    agg = SlidingWindowAggregator()
    stats = agg.stats(300)
    assert stats.total == 0
    assert stats.error_rate == 0.0
    assert stats.burn_rate == 0.0
    assert stats.p50_ms is None and stats.p95_ms is None and stats.p99_ms is None


def test_window_with_no_events_in_range_is_empty():
    agg = SlidingWindowAggregator()
    agg.add(0, 5.0, True)
    stats = agg.stats(300, now=100000)
    assert stats.total == 0
    assert stats.burn_rate == 0.0


def test_out_of_order_within_lateness_is_kept():
    agg = SlidingWindowAggregator(lateness_seconds=10)
    agg.add(1000, 1.0, False)
    assert agg.add(995, 2.0, False) is True
    assert agg.watermark == 1000
    assert agg.stats(300).total == 2


def test_out_of_order_beyond_lateness_is_dropped():
    agg = SlidingWindowAggregator(lateness_seconds=10)
    agg.add(1000, 1.0, False)
    assert agg.add(989, 3.0, False) is False
    assert agg.late_dropped == 1
    assert agg.accepted == 1
    assert agg.stats(300).total == 1


def test_aggregator_rejects_bad_arguments():
    with pytest.raises(ValueError):
        SlidingWindowAggregator(slo_target=1.0)
    with pytest.raises(ValueError):
        SlidingWindowAggregator(lateness_seconds=-1)
    agg = SlidingWindowAggregator()
    with pytest.raises(ValueError):
        agg.add(1, -5.0, False)
    with pytest.raises(ValueError):
        agg.stats(0)


# ---------- ingestion ----------

def test_ingest_counts_accepted_and_groups_by_service_and_route():
    analyzer = SloLogAnalyzer()
    analyzer.ingest_lines([
        line(service="api", route="/a"),
        line(service="api", route="/b"),
        line(service="web", route="/a"),
    ])
    report = analyzer.report()
    assert report.lines == 3
    assert report.accepted == 3
    assert sorted(report.groups) == ["api", "web"]
    assert sorted(report.groups["api"]) == ["/a", "/b"]
    assert report.groups["api"]["/a"][0].total == 1


def test_iso_timestamp_matches_epoch():
    analyzer = SloLogAnalyzer()
    analyzer.ingest_line(
        json.dumps({"service": "api", "route": "/x", "ts": "1970-01-01T00:16:40Z",
                    "latency_ms": 1, "status": 200})
    )
    analyzer.ingest_line(line(ts=1000))
    stats = analyzer.report().groups["api"]["/x"][0]
    assert stats.total == 2
    assert analyzer.report().malformed == {}


def test_malformed_lines_are_counted_by_reason():
    analyzer = SloLogAnalyzer()
    bad = [
        "not json",
        "[]",
        "",
        json.dumps({"service": "", "route": "/x", "ts": 1, "latency_ms": 1, "status": 200}),
        json.dumps({"service": "api", "route": "/x", "ts": "nope", "latency_ms": 1, "status": 200}),
        json.dumps({"service": "api", "route": "/x", "ts": 1, "latency_ms": -1, "status": 200}),
        json.dumps({"service": "api", "route": "/x", "ts": 1, "latency_ms": 1, "status": 700}),
        json.dumps({"service": "api", "route": "/x", "ts": 1, "latency_ms": True, "status": 200}),
    ]
    for text in bad:
        assert analyzer.ingest_line(text) is False
    analyzer.ingest_line(line())
    report = analyzer.report()
    assert report.lines == len(bad) + 1
    assert report.accepted == 1
    assert report.malformed == {
        "bad_latency": 2,
        "bad_service": 1,
        "bad_status": 1,
        "bad_timestamp": 1,
        "empty_line": 1,
        "invalid_json": 1,
        "not_an_object": 1,
    }


def test_late_events_are_reported_in_digest():
    analyzer = SloLogAnalyzer(lateness_seconds=5)
    analyzer.ingest_lines([line(ts=1000), line(ts=900)])
    report = analyzer.report()
    assert report.late_dropped == 1
    assert report.accepted == 1


# ---------- alerts ----------

def test_page_alert_when_all_requests_fail():
    analyzer = SloLogAnalyzer()
    analyzer.ingest_lines(line(ts=1000 + i, status=503) for i in range(10))
    report = analyzer.report()
    assert len(report.alerts) == 1
    alert = report.alerts[0]
    assert alert.severity == PAGE
    assert alert.service == "api" and alert.route == "/x"
    assert alert.burn_5m == pytest.approx(1000.0)


def test_ticket_alert_at_ten_times_burn():
    analyzer = SloLogAnalyzer(slo_target=0.999)
    records = [line(ts=1000 + i, status=500 if i == 0 else 200) for i in range(100)]
    analyzer.ingest_lines(records)
    report = analyzer.report()
    assert len(report.alerts) == 1
    alert = report.alerts[0]
    # burn 10 is below the page threshold 14.4 but above the ticket threshold 6.0
    assert alert.severity == TICKET
    assert alert.burn_1h == pytest.approx(10.0)
    assert alert.burn_6h == pytest.approx(10.0)


def test_no_alert_below_ticket_threshold():
    analyzer = SloLogAnalyzer(slo_target=0.999)
    records = [line(ts=1000 + i, status=500 if i < 5 else 200) for i in range(1000)]
    analyzer.ingest_lines(records)
    # error rate 0.5% -> burn 5.0 < 6.0
    assert analyzer.report().alerts == []


def test_custom_thresholds_change_severity():
    analyzer = SloLogAnalyzer(page_burn=2000.0, ticket_burn=500.0)
    analyzer.ingest_lines(line(ts=1000 + i, status=500) for i in range(10))
    assert analyzer.report().alerts[0].severity == TICKET


@pytest.mark.parametrize("kwargs", [{"page_burn": 0}, {"ticket_burn": -1}, {"page_burn": True}])
def test_invalid_burn_thresholds_rejected(kwargs):
    with pytest.raises((TypeError, ValueError)):
        SloLogAnalyzer(**kwargs)


def test_zero_traffic_report_has_no_alerts():
    report = SloLogAnalyzer().report()
    assert report.lines == 0
    assert report.groups == {}
    assert report.alerts == []


# ---------- deterministic digests ----------

def _sample_analyzer():
    analyzer = SloLogAnalyzer(slo_target=0.999)
    records = [line(ts=1000 + i, status=500 if i == 0 else 200, service="web", route="/a")
               for i in range(100)]
    records += [line(ts=1000 + i, status=503, service="api", route="/b") for i in range(10)]
    records += ["garbage"]
    analyzer.ingest_lines(records)
    return analyzer


def test_render_is_deterministic():
    first = _sample_analyzer().report()
    second = _sample_analyzer().report()
    assert render_json(first) == render_json(second)
    assert render_markdown(first) == render_markdown(second)


def test_json_digest_contents():
    digest = json.loads(render_json(_sample_analyzer().report()))
    assert digest["lines"] == 111
    assert digest["accepted"] == 110
    assert digest["malformed"] == {"invalid_json": 1}
    assert [a["service"] for a in digest["alerts"]] == ["api", "web"]
    assert digest["alerts"][0]["severity"] == PAGE
    assert digest["alerts"][1]["severity"] == TICKET


def test_markdown_digest_contains_alerts_and_malformed():
    text = render_markdown(_sample_analyzer().report())
    assert text.startswith("# SLO incident digest")
    assert "| page | api | /b |" in text
    assert "| ticket | web | /a |" in text
    assert "| invalid_json | 1 |" in text


def test_empty_markdown_digest():
    text = render_markdown(SloLogAnalyzer().report())
    assert "No alerts." in text
    assert "No traffic." in text
