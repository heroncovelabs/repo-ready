"""Tests for the SLO window aggregator and JSONL log analyzer."""

from __future__ import annotations

import json

import pytest

from repo_ready.slo_log_analyzer_l23_c03 import (
    SEVERITY_NONE,
    SEVERITY_PAGE,
    SEVERITY_TICKET,
    MalformedRecord,
    SloLogAnalyzer,
    evaluate_alerts,
    parse_record,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_c03 import (
    SlidingWindowAggregator,
    WindowStats,
    burn_rate,
    nearest_rank,
    percentiles,
    validate_slo_target,
)


def _line(ts, status=200, latency=10.0, service="api", route="/x"):
    return json.dumps(
        {"ts": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    )


def _stats(b5, b1, b6):
    def make(name, burn):
        return WindowStats(name, 0.0, 1, 0, 0.0, burn, 1.0, 1.0, 1.0)

    return {"5m": make("5m", b5), "1h": make("1h", b1), "6h": make("6h", b6)}


# --- percentiles and burn rate -------------------------------------------

def test_nearest_rank_exact_values():
    values = list(range(1, 11))
    assert nearest_rank(values, 50) == 5
    assert nearest_rank(values, 95) == 10
    assert nearest_rank(values, 99) == 10
    assert nearest_rank([10, 20, 30, 40], 50) == 20
    assert nearest_rank([10, 20, 30, 40], 95) == 40
    assert nearest_rank([7], 1) == 7


def test_nearest_rank_empty_and_bad_percent():
    assert nearest_rank([], 50) is None
    with pytest.raises(ValueError):
        nearest_rank([1], 0)
    with pytest.raises(ValueError):
        nearest_rank([1], 101)
    with pytest.raises(TypeError):
        nearest_rank([1], True)


def test_percentiles_are_order_independent():
    assert percentiles([40, 10, 30, 20]) == {"p50": 20, "p95": 40, "p99": 40}
    assert percentiles([]) == {"p50": None, "p95": None, "p99": None}


def test_burn_rate_and_target_validation():
    assert burn_rate(0.0, 0.999) == 0.0
    assert burn_rate(0.002, 0.999) == pytest.approx(2.0)
    assert burn_rate(1.0, 0.99) == pytest.approx(100.0)
    for bad in (0.0, 1.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError):
            validate_slo_target(bad)
    with pytest.raises(TypeError):
        validate_slo_target("0.99")
    with pytest.raises(ValueError):
        burn_rate(-0.1, 0.99)


# --- sliding windows -------------------------------------------------------

def test_window_boundary_is_half_open():
    agg = SlidingWindowAggregator(0.99)
    agg.add(700.0, 5.0, True)  # exactly 300 s before now: outside 5m
    agg.add(701.0, 7.0, False)
    agg.add(1000.0, 9.0, True)
    s5 = agg.stats("5m", 1000.0)
    assert s5.requests == 2
    assert s5.errors == 1
    assert s5.error_rate == 0.5
    assert s5.burn_rate == pytest.approx(50.0)
    assert s5.p50_ms == 7.0
    assert s5.p99_ms == 9.0


def test_zero_traffic_window_has_no_division_error():
    agg = SlidingWindowAggregator()
    s = agg.stats("1h", 5000.0)
    assert s.requests == 0
    assert s.error_rate == 0.0
    assert s.burn_rate == 0.0
    assert s.p50_ms is None and s.p95_ms is None and s.p99_ms is None


def test_stats_rejects_unknown_window_and_bad_now():
    agg = SlidingWindowAggregator()
    with pytest.raises(ValueError):
        agg.stats("2h", 0.0)
    with pytest.raises(ValueError):
        agg.stats("5m", float("inf"))


def test_add_rejects_malformed_values():
    agg = SlidingWindowAggregator()
    with pytest.raises(ValueError):
        agg.add(1.0, -1.0, False)
    with pytest.raises(ValueError):
        agg.add(float("nan"), 1.0, False)
    with pytest.raises(TypeError):
        agg.add(1.0, "fast", False)


def test_prune_drops_old_events():
    agg = SlidingWindowAggregator()
    agg.add(1.0, 1.0, False)
    agg.add(5.0, 1.0, False)
    assert agg.prune(1.0) == 1
    assert len(agg) == 1


# --- record parsing -------------------------------------------------------

def test_parse_record_accepts_epoch_and_iso_timestamps():
    rec = parse_record(_line(10, status=503))
    assert rec.timestamp == 10.0
    assert rec.error is True
    iso = parse_record(
        json.dumps({"ts": "1970-01-01T00:00:10Z", "service": "a", "route": "/r",
                    "latency_ms": 1, "status": 200})
    )
    assert iso.timestamp == 10.0
    assert iso.error is False


@pytest.mark.parametrize(
    "line, reason",
    [
        ("{not json", "invalid_json"),
        ("[1, 2]", "not_object"),
        ('{"ts": 1, "service": "a"}', "missing_field"),
        (_line("yesterday"), "bad_timestamp"),
        (_line(True), "bad_timestamp"),
        (_line(1, service=""), "bad_service"),
        (_line(1, route="  "), "bad_route"),
        (_line(1, latency=-1), "bad_latency"),
        (_line(1, latency=True), "bad_latency"),
        (_line(1, status=99), "bad_status"),
        (_line(1, status=600), "bad_status"),
        (_line(1, status=200.0), "bad_status"),
    ],
)
def test_parse_record_reasons(line, reason):
    with pytest.raises(MalformedRecord) as info:
        parse_record(line)
    assert info.value.reason == reason


# --- analyzer -------------------------------------------------------------

def test_malformed_lines_are_counted_not_raised():
    a = SloLogAnalyzer()
    accepted = a.ingest(["", "garbage", _line(1), "[]", _line(2, status=700)])
    assert accepted == 1
    assert a.total_lines == 5
    assert a.malformed == 4
    assert a.malformed_reasons == {
        "bad_status": 1,
        "blank_line": 1,
        "invalid_json": 1,
        "not_object": 1,
    }


def test_out_of_order_within_lateness_is_accepted():
    a = SloLogAnalyzer(lateness_seconds=60)
    a.ingest([_line(1000), _line(950), _line(940)])
    assert a.accepted == 3
    assert a.late == 0
    assert a.watermark == 1000.0


def test_event_beyond_lateness_horizon_is_late():
    a = SloLogAnalyzer(lateness_seconds=60)
    a.ingest([_line(1000), _line(939)])
    assert a.late == 1
    assert a.accepted == 1


def test_groups_by_service_and_route():
    a = SloLogAnalyzer()
    a.ingest([_line(10, service="api", route="/a"), _line(10, service="api", route="/b"),
              _line(10, service="web", route="/a")])
    keys = [(r["service"], r["route"]) for r in a.report()["routes"]]
    assert keys == [("api", "/a"), ("api", "/b"), ("web", "/a")]


def test_page_alert_when_fast_windows_burn():
    a = SloLogAnalyzer(slo_target=0.999)
    # 20 requests in the last minute, all 500s: burn rate 1000 in 5m and 1h.
    a.ingest(_line(1000 + i, status=500) for i in range(20))
    route = a.report()["routes"][0]
    assert route["windows"]["5m"]["requests"] == 20
    assert route["windows"]["5m"]["burn_rate"] == pytest.approx(1000.0)
    assert route["severity"] == SEVERITY_PAGE
    assert a.report()["summary"] == {"page": 1, "ticket": 0, "none": 0}


def test_healthy_route_has_no_alert_and_zero_burn():
    a = SloLogAnalyzer()
    a.ingest(_line(1000 + i) for i in range(5))
    route = a.report()["routes"][0]
    assert route["severity"] == SEVERITY_NONE
    assert route["windows"]["6h"]["burn_rate"] == 0.0
    assert route["reasons"] == []


def test_evaluate_alerts_thresholds():
    assert evaluate_alerts(_stats(14.4, 14.4, 0.0)).severity == SEVERITY_PAGE
    assert evaluate_alerts(_stats(14.39, 14.4, 0.0)).severity == SEVERITY_NONE
    assert evaluate_alerts(_stats(20.0, 0.0, 0.0)).severity == SEVERITY_NONE
    ticket = evaluate_alerts(_stats(1.0, 6.0, 6.0))
    assert ticket.severity == SEVERITY_TICKET
    assert ticket.reasons == ("1h and 6h burn rate >= 6",)
    assert evaluate_alerts(_stats(1.0, 6.0, 5.9)).severity == SEVERITY_NONE
    both = evaluate_alerts(_stats(15.0, 15.0, 15.0))
    assert both.severity == SEVERITY_PAGE
    assert len(both.reasons) == 2


def test_report_is_deterministic():
    lines = [_line(1000 + i, status=500 if i % 3 == 0 else 200, latency=float(i))
             for i in range(30)] + ["junk"]

    def run():
        a = SloLogAnalyzer(slo_target=0.99)
        a.ingest(lines)
        report = a.report()
        return render_json(report), render_markdown(report)

    first = run()
    assert first == run()
    assert '"malformed_reasons": {\n      "invalid_json": 1\n    }' in first[0]
    assert "| api | /x | page | 5m |" in first[1]
    assert first[1].endswith("\n")
