import json

import pytest

from repo_ready.slo_log_analyzer_l23_b03 import (
    PAGE_BURN_RATE,
    TICKET_BURN_RATE,
    ServiceLogAnalyzer,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_b03 import (
    SlidingWindows,
    burn_rate,
    nearest_rank,
)


def _line(ts, status=200, latency=10.0, service="api", route="/x"):
    return json.dumps(
        {"timestamp": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    )


# --- nearest_rank and burn_rate ---------------------------------------------

def test_nearest_rank_exact_values():
    values = [float(v) for v in range(1, 11)]
    assert nearest_rank(values, 50) == 5.0
    assert nearest_rank(values, 95) == 10.0
    assert nearest_rank(values, 99) == 10.0
    assert nearest_rank(values, 10) == 1.0


def test_nearest_rank_empty_and_bad_percentile():
    assert nearest_rank([], 50) is None
    with pytest.raises(ValueError):
        nearest_rank([1.0], 0)
    with pytest.raises(ValueError):
        nearest_rank([1.0], 101)


def test_burn_rate_values_and_thresholds():
    assert burn_rate(1, 100, 0.99) == pytest.approx(1.0)
    assert burn_rate(0, 100, 0.99) == 0.0
    assert burn_rate(0, 0, 0.99) == 0.0
    assert burn_rate(20, 100, 0.99) == pytest.approx(20.0)


@pytest.mark.parametrize(
    "errors, total, target",
    [(-1, 10, 0.99), (11, 10, 0.99), (1, 10, 1.0), (1, 10, 0.0), (1, 10, float("nan"))],
)
def test_burn_rate_rejects_invalid(errors, total, target):
    with pytest.raises(ValueError):
        burn_rate(errors, total, target)


# --- sliding windows ---------------------------------------------------------

def test_window_boundaries_are_half_open():
    store = SlidingWindows()
    store.add(0.0, 1.0, False)
    store.add(300.0, 2.0, False)
    stats = store.stats("5m", now=300.0)
    # (0, 300] excludes the event exactly at 0.
    assert stats.total == 1
    assert stats.p50_ms == 2.0


def test_stats_percentiles_and_errors():
    store = SlidingWindows()
    for i in range(1, 11):
        store.add(float(i), float(i * 10), i > 8)
    stats = store.stats("5m")
    assert stats.total == 10
    assert stats.errors == 2
    assert stats.p50_ms == 50.0
    assert stats.p95_ms == 100.0
    assert stats.p99_ms == 100.0
    assert stats.error_rate == pytest.approx(0.2)


def test_out_of_order_within_lateness_is_kept():
    store = SlidingWindows(lateness_seconds=60.0)
    assert store.add(100.0, 5.0, False)
    assert store.add(50.0, 7.0, False)
    assert store.add(40.0, 9.0, False)  # exactly watermark - lateness: accepted
    assert store.stats("5m").total == 3
    assert store.late_dropped == 0


def test_out_of_order_beyond_lateness_is_dropped():
    store = SlidingWindows(lateness_seconds=60.0)
    store.add(100.0, 5.0, False)
    assert store.add(39.0, 7.0, False) is False
    assert store.late_dropped == 1
    assert store.stats("5m").total == 1


def test_zero_traffic_window_has_no_division_error():
    store = SlidingWindows()
    stats = store.stats("1h", now=1000.0)
    assert stats.total == 0
    assert stats.p99_ms is None
    assert stats.error_rate == 0.0
    assert store.burn("6h", 0.999, now=1000.0) == 0.0


def test_unknown_window_and_bad_inputs_raise():
    store = SlidingWindows()
    with pytest.raises(KeyError):
        store.stats("2d")
    with pytest.raises(ValueError):
        store.add(float("inf"), 1.0, False)
    with pytest.raises(ValueError):
        store.add(1.0, -1.0, False)
    with pytest.raises(ValueError):
        SlidingWindows(lateness_seconds=-1)
    with pytest.raises(ValueError):
        SlidingWindows(windows={"bad": 0})


# --- analyzer ingestion ------------------------------------------------------

def test_malformed_lines_are_counted_not_fatal():
    analyzer = ServiceLogAnalyzer()
    lines = [
        _line(1.0),
        "{not json",
        "[1, 2]",
        "",
        json.dumps({"timestamp": "x", "service": "api", "route": "/x", "latency_ms": 1, "status": 200}),
        json.dumps({"timestamp": 1, "service": "", "route": "/x", "latency_ms": 1, "status": 200}),
        json.dumps({"timestamp": 1, "service": "api", "route": "/x", "latency_ms": -1, "status": 200}),
        json.dumps({"timestamp": 1, "service": "api", "route": "/x", "latency_ms": 1}),
        json.dumps({"timestamp": 1, "service": "api", "route": "/x", "latency_ms": 1, "status": True}),
    ]
    assert analyzer.ingest_lines(lines) == 1
    assert analyzer.lines_read == 9
    assert analyzer.malformed == {
        "invalid_json": 1,
        "not_an_object": 1,
        "blank_line": 1,
        "invalid_timestamp": 1,
        "invalid_service": 1,
        "invalid_latency": 1,
        "missing_status": 1,
        "invalid_status": 1,
    }


def test_error_flag_fallback_and_status_threshold():
    analyzer = ServiceLogAnalyzer()
    analyzer.ingest_line(_line(1.0, status=500))
    analyzer.ingest_line(_line(2.0, status=499))
    analyzer.ingest_line(json.dumps({"timestamp": 3, "service": "api", "route": "/x", "latency_ms": 1, "error": True}))
    stats = analyzer.report()[0].windows["5m"]
    assert stats.total == 3
    assert stats.errors == 2


def test_groups_split_by_service_and_route():
    analyzer = ServiceLogAnalyzer()
    analyzer.ingest_line(_line(1.0, service="web", route="/b"))
    analyzer.ingest_line(_line(2.0, service="api", route="/a"))
    analyzer.ingest_line(_line(3.0, service="api", route="/b"))
    keys = [(r.service, r.route) for r in analyzer.report()]
    assert keys == [("api", "/a"), ("api", "/b"), ("web", "/b")]


def test_late_records_for_a_group_are_counted():
    analyzer = ServiceLogAnalyzer(lateness_seconds=10.0)
    analyzer.ingest_line(_line(1000.0))
    assert analyzer.ingest_line(_line(100.0)) is False
    assert analyzer.late_dropped == 1
    assert analyzer.accepted == 1


# --- alert severity ----------------------------------------------------------

def _burst(analyzer, ts, errors, total, service="api", route="/x"):
    for i in range(total):
        analyzer.ingest_line(_line(ts + i * 0.001, status=500 if i < errors else 200, service=service, route=route))


def test_page_when_5m_and_1h_burn_fast():
    analyzer = ServiceLogAnalyzer(slo_target=0.99)
    # 20% errors on a 1% budget: burn rate 20 >= 14.4 in every window.
    _burst(analyzer, 1000.0, errors=20, total=100)
    report = analyzer.report()[0]
    assert report.burn_rates["5m"] == pytest.approx(20.0)
    assert report.severity == "page"


def test_ticket_severity_from_1h_and_6h():
    analyzer = ServiceLogAnalyzer(slo_target=0.99)
    # One event per second for 1000 s; every block of 100 has 8 errors, so
    # every window (5m covers 700..999 with 24 errors of 300) has an 8% error
    # rate -> burn rate 8: at least the ticket threshold, below the page one.
    for i in range(1000):
        analyzer.ingest_line(_line(float(i), status=500 if i % 100 < 8 else 200))
    report = analyzer.report()[0]
    assert report.burn_rates["1h"] == pytest.approx(8.0)
    assert report.burn_rates["6h"] == pytest.approx(8.0)
    assert TICKET_BURN_RATE <= report.burn_rates["1h"] < PAGE_BURN_RATE
    assert report.severity == "ticket"


def test_healthy_traffic_is_ok():
    analyzer = ServiceLogAnalyzer(slo_target=0.99)
    _burst(analyzer, 1000.0, errors=0, total=50)
    assert analyzer.report()[0].severity == "ok"


# --- deterministic reports ---------------------------------------------------

def _sample_analyzer():
    analyzer = ServiceLogAnalyzer(slo_target=0.99)
    _burst(analyzer, 1000.0, errors=20, total=100, service="web", route="/b")
    _burst(analyzer, 1000.0, errors=0, total=10, service="api", route="/a")
    analyzer.ingest_line("garbage")
    return analyzer


def test_json_digest_is_deterministic_and_structured():
    first = render_json(_sample_analyzer())
    second = render_json(_sample_analyzer())
    assert first == second
    payload = json.loads(first)
    assert payload["lines_read"] == 111
    assert payload["accepted"] == 110
    assert payload["malformed"] == {"invalid_json": 1}
    assert [g["service"] for g in payload["groups"]] == ["api", "web"]
    assert payload["alerts"] == [{"service": "web", "route": "/b", "severity": "page"}]


def test_markdown_digest_is_deterministic():
    first = render_markdown(_sample_analyzer())
    assert first == render_markdown(_sample_analyzer())
    assert "| web | /b | page |" in first
    assert "- Malformed: 1" in first
    assert first.startswith("# SLO incident digest")


def test_empty_analyzer_reports_cleanly():
    analyzer = ServiceLogAnalyzer()
    assert analyzer.report() == []
    assert "No groups." in render_markdown(analyzer)
    assert json.loads(render_json(analyzer))["groups"] == []


def test_invalid_analyzer_config_raises():
    with pytest.raises(ValueError):
        ServiceLogAnalyzer(slo_target=1.0)
    with pytest.raises(ValueError):
        ServiceLogAnalyzer(lateness_seconds=-5)
