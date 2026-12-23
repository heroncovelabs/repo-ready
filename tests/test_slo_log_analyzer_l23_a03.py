import json

import pytest

from repo_ready.slo_log_analyzer_l23_a03 import SloLogAnalyzer
from repo_ready.slo_windows_l23_a03 import (
    nearest_rank_percentile,
    validate_slo_target,
    window_stats,
)


def _line(ts, status=200, latency=10, service="api", route="/x"):
    return json.dumps(
        {"ts": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    )


# ---- nearest-rank percentiles -------------------------------------------

def test_nearest_rank_percentiles_exact():
    values = [15, 20, 35, 40, 50]
    assert nearest_rank_percentile(values, 50) == 35
    assert nearest_rank_percentile(values, 95) == 50
    assert nearest_rank_percentile(values, 99) == 50
    assert nearest_rank_percentile(values, 30) == 20


def test_nearest_rank_single_value_and_unsorted_input():
    assert nearest_rank_percentile([7], 99) == 7
    assert nearest_rank_percentile([9, 1, 5], 50) == 5


def test_nearest_rank_rejects_empty_and_bad_percentile():
    with pytest.raises(ValueError):
        nearest_rank_percentile([], 50)
    with pytest.raises(ValueError):
        nearest_rank_percentile([1], 0)
    with pytest.raises(ValueError):
        nearest_rank_percentile([1], 101)


# ---- slo target ----------------------------------------------------------

@pytest.mark.parametrize("bad", [0, 1, 1.5, -0.1, float("nan"), True, "0.9"])
def test_slo_target_rejects_invalid(bad):
    with pytest.raises(ValueError):
        validate_slo_target(bad)


# ---- window aggregation --------------------------------------------------

def test_window_membership_and_burn_rate():
    now = 10000.0
    events = [
        (9900.0, 100.0, False),  # age 100: in 5m, 1h, 6h
        (9000.0, 200.0, True),   # age 1000: in 1h, 6h
        (3000.0, 300.0, False),  # age 7000: in 6h only
    ]
    by_name = {w.name: w for w in window_stats(events, now, 0.999)}
    assert by_name["5m"].total == 1 and by_name["5m"].errors == 0
    assert by_name["5m"].burn_rate == 0.0
    assert by_name["1h"].total == 2 and by_name["1h"].errors == 1
    assert by_name["1h"].error_ratio == pytest.approx(0.5)
    assert by_name["1h"].burn_rate == pytest.approx(500.0)
    assert by_name["6h"].total == 3
    assert by_name["6h"].p50_ms == 200.0
    assert by_name["6h"].p99_ms == 300.0


def test_window_boundaries_are_open_at_start_closed_at_now():
    now = 10000.0
    events = [(now - 300.0, 5.0, False), (now, 6.0, False)]
    by_name = {w.name: w for w in window_stats(events, now, 0.99)}
    assert by_name["5m"].total == 1
    assert by_name["5m"].p50_ms == 6.0


def test_zero_traffic_windows_have_no_division_error():
    for w in window_stats([], 5000.0, 0.999):
        assert w.total == 0
        assert w.error_ratio == 0.0
        assert w.burn_rate == 0.0
        assert w.p50_ms is None and w.p95_ms is None and w.p99_ms is None


# ---- ingestion -----------------------------------------------------------

def test_malformed_lines_are_counted_not_raised():
    analyzer = SloLogAnalyzer()
    analyzer.ingest_lines(
        [
            _line(1000),
            "",
            "   ",
            "{not json",
            "[1, 2]",
            _line(1001, status=99),
            _line(1002, status=True),
            json.dumps({"ts": True, "service": "a", "route": "/", "latency_ms": 1, "status": 200}),
            json.dumps({"ts": 1000, "service": "", "route": "/", "latency_ms": 1, "status": 200}),
            json.dumps({"ts": 1000, "service": "a", "route": "/", "latency_ms": -1, "status": 200}),
        ]
    )
    assert analyzer.accepted == 1
    assert analyzer.malformed == 7
    assert analyzer.malformed_reasons["invalid_json"] == 1
    assert analyzer.malformed_reasons["bad_status"] == 2
    assert analyzer.malformed_reasons["bad_ts"] == 1
    assert analyzer.malformed_reasons["bad_service"] == 1
    assert analyzer.malformed_reasons["bad_latency"] == 1
    assert analyzer.malformed_reasons["not_an_object"] == 1


def test_out_of_order_within_horizon_kept_and_late_dropped():
    analyzer = SloLogAnalyzer(lateness_seconds=60)
    analyzer.ingest_lines([_line(1000), _line(1100), _line(1050), _line(1039)])
    assert analyzer.watermark == 1100
    assert analyzer.accepted == 3
    assert analyzer.late == 1
    assert analyzer.groups()[0].windows[0].total == 3


def test_negative_lateness_rejected():
    with pytest.raises(ValueError):
        SloLogAnalyzer(lateness_seconds=-1)


# ---- alerts --------------------------------------------------------------

def test_page_alert_when_fast_windows_burn():
    analyzer = SloLogAnalyzer(slo_target=0.999)
    analyzer.ingest_lines([_line(100000, status=500) for _ in range(100)])
    alerts = analyzer.alerts()
    assert len(alerts) == 1
    assert alerts[0].severity == "page"
    assert alerts[0].windows == ("5m", "1h")
    assert alerts[0].burn_rates["5m"] == pytest.approx(1000.0)


def test_ticket_alert_when_slow_windows_burn_but_not_fast():
    now = 100000
    lines = [_line(now - 7200) for _ in range(99)]
    lines.append(_line(now - 7200, status=500))
    lines += [_line(now - 1000) for _ in range(99)]
    lines.append(_line(now - 1000, status=500))
    lines.append(_line(now))
    analyzer = SloLogAnalyzer(slo_target=0.999)
    analyzer.ingest_lines(lines)
    alerts = analyzer.alerts()
    assert len(alerts) == 1
    assert alerts[0].severity == "ticket"
    assert alerts[0].windows == ("1h", "6h")
    assert alerts[0].burn_rates["1h"] == pytest.approx((1 / 101) / 0.001)
    assert alerts[0].burn_rates["6h"] == pytest.approx((2 / 201) / 0.001)


def test_no_alert_when_healthy():
    analyzer = SloLogAnalyzer()
    analyzer.ingest_lines([_line(1000 + i) for i in range(10)])
    assert analyzer.alerts() == ()


# ---- zero traffic and determinism ----------------------------------------

def test_empty_analyzer_reports_zero_traffic():
    analyzer = SloLogAnalyzer()
    assert analyzer.groups() == ()
    assert analyzer.alerts() == ()
    report = analyzer.report()
    assert report["evaluated_at"] is None
    assert report["groups"] == []
    assert "No alerts." in analyzer.to_markdown()
    assert "No traffic." in analyzer.to_markdown()


def test_reports_are_deterministic_and_grouped():
    lines = [
        _line(100000, status=500, service="web", route="/b"),
        _line(100001, latency=20, service="api", route="/a"),
        _line(100002, latency=30, service="api", route="/a"),
    ]
    first = SloLogAnalyzer()
    first.ingest_lines(lines)
    second = SloLogAnalyzer()
    second.ingest_lines(list(lines))
    assert first.to_json() == second.to_json()
    assert first.to_markdown() == second.to_markdown()

    report = json.loads(first.to_json())
    keys = [(g["service"], g["route"]) for g in report["groups"]]
    assert keys == [("api", "/a"), ("web", "/b")]
    api_5m = report["groups"][0]["windows"][0]
    assert api_5m["name"] == "5m"
    assert api_5m["total"] == 2
    assert api_5m["p50_ms"] == 20.0
    assert api_5m["p99_ms"] == 30.0
    assert report["alerts"][0]["service"] == "web"
    assert report["alerts"][0]["severity"] == "page"
