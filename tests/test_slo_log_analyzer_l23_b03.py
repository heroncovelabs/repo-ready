import json

import pytest

from repo_ready.slo_log_analyzer_l23_b03 import (
    PAGE_BURN_RATE,
    TICKET_BURN_RATE,
    analyze_lines,
    evaluate_alerts,
    parse_record,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_b03 import (
    Sample,
    SlidingWindowStore,
    compute_window_stats,
    nearest_rank,
)


def _line(ts, status=200, latency=10.0, service="api", route="/items"):
    return json.dumps(
        {"ts": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    )


# ---------- nearest_rank ----------


def test_nearest_rank_exact_values_on_1_to_10():
    values = [float(v) for v in range(1, 11)]
    assert nearest_rank(values, 50) == 5.0
    assert nearest_rank(values, 95) == 10.0
    assert nearest_rank(values, 99) == 10.0
    assert nearest_rank(values, 10) == 1.0


def test_nearest_rank_single_value_and_empty():
    assert nearest_rank([7.5], 99) == 7.5
    assert nearest_rank([], 50) is None


def test_nearest_rank_rejects_bad_percentile():
    with pytest.raises(ValueError):
        nearest_rank([1.0], 0)
    with pytest.raises(ValueError):
        nearest_rank([1.0], 101)
    with pytest.raises(TypeError):
        nearest_rank([1.0], "50")


# ---------- window aggregation ----------


def test_window_is_half_open_on_the_left():
    samples = [
        Sample(700.0, "api", "/a", 1.0, False),  # exactly now-300: excluded
        Sample(700.5, "api", "/a", 2.0, True),
        Sample(1000.0, "api", "/a", 3.0, False),  # exactly now: included
    ]
    stats = compute_window_stats(samples, 1000.0, "5m", 300.0, 0.999)
    assert stats.total == 2
    assert stats.errors == 1
    assert stats.p50_ms == 2.0
    assert stats.p99_ms == 3.0


def test_burn_rate_is_error_rate_over_budget():
    samples = [Sample(float(t), "api", "/a", 1.0, t < 10) for t in range(100)]
    stats = compute_window_stats(samples, 99.0, "1h", 3600.0, 0.99)
    assert stats.total == 100
    assert stats.errors == 10
    assert stats.error_rate == pytest.approx(0.1)
    assert stats.burn_rate == pytest.approx(10.0)


def test_zero_traffic_window_has_no_division_error():
    stats = compute_window_stats([], 1000.0, "5m", 300.0)
    assert stats.total == 0
    assert stats.errors == 0
    assert stats.error_rate == 0.0
    assert stats.burn_rate == 0.0
    assert stats.p50_ms is None
    assert stats.p95_ms is None
    assert stats.p99_ms is None


def test_store_rejects_bad_configuration():
    with pytest.raises(ValueError):
        SlidingWindowStore(slo_target=1.0)
    with pytest.raises(ValueError):
        SlidingWindowStore(slo_target=0.0)
    with pytest.raises(ValueError):
        SlidingWindowStore(lateness_seconds=-1)
    with pytest.raises(TypeError):
        SlidingWindowStore(lateness_seconds=True)


def test_out_of_order_within_horizon_is_kept_and_beyond_is_late():
    store = SlidingWindowStore(lateness_seconds=10.0)
    assert store.add(Sample(100.0, "api", "/a", 1.0, False))
    assert store.add(Sample(95.0, "api", "/a", 2.0, False))  # 5s late, kept
    assert not store.add(Sample(89.0, "api", "/a", 3.0, False))  # 11s late, dropped
    assert store.accepted_count == 2
    assert store.late_count == 1
    stats = store.window_stats("api", "/a")["5m"]
    assert stats.total == 2


def test_window_stats_default_now_is_newest_timestamp():
    store = SlidingWindowStore(lateness_seconds=1000.0)
    store.add(Sample(1000.0, "api", "/a", 5.0, True))
    store.add(Sample(100.0, "api", "/a", 5.0, False))
    stats = store.window_stats("api", "/a")
    assert stats["5m"].total == 1
    assert stats["6h"].total == 2
    assert stats["5m"].errors == 1


def test_unknown_key_reports_zero_traffic():
    store = SlidingWindowStore()
    stats = store.window_stats("nope", "/none", now=50.0)
    assert set(stats) == {"5m", "1h", "6h"}
    assert all(s.total == 0 and s.burn_rate == 0.0 for s in stats.values())


# ---------- parsing and malformed lines ----------


def test_parse_record_accepts_valid_object():
    sample = parse_record({"ts": 5, "service": " api ", "route": "/x", "latency_ms": 2.5, "status": 503})
    assert sample == Sample(5.0, "api", "/x", 2.5, True)


@pytest.mark.parametrize(
    "record",
    [
        [1, 2],
        {"ts": 1, "service": "api", "route": "/x", "latency_ms": 1.0},
        {"ts": True, "service": "api", "route": "/x", "latency_ms": 1.0, "status": 200},
        {"ts": 1, "service": "", "route": "/x", "latency_ms": 1.0, "status": 200},
        {"ts": 1, "service": "api", "route": "/x", "latency_ms": -1.0, "status": 200},
        {"ts": 1, "service": "api", "route": "/x", "latency_ms": 1.0, "status": 99},
        {"ts": 1, "service": "api", "route": "/x", "latency_ms": 1.0, "status": 600},
        {"ts": 1, "service": "api", "route": "/x", "latency_ms": 1.0, "status": "200"},
    ],
)
def test_parse_record_rejects_malformed(record):
    with pytest.raises(ValueError):
        parse_record(record)


def test_malformed_lines_are_counted_without_crashing():
    lines = [
        _line(1.0),
        "",
        "{not json",
        "[1, 2, 3]",
        _line(2.0, status=500),
        '{"ts": 3, "service": "api", "route": "/items", "latency_ms": 1}',
    ]
    result = analyze_lines(lines)
    assert result.lines_read == 6
    assert result.accepted == 2
    assert result.malformed_count == 3
    assert [m.line_number for m in result.malformed] == [3, 4, 6]
    assert result.malformed[0].reason.startswith("Expecting")


def test_empty_input_produces_empty_report():
    result = analyze_lines([])
    assert result.lines_read == 0
    assert result.accepted == 0
    assert evaluate_alerts(result.store) == []
    assert "| service |" in render_markdown(result)


# ---------- alerts ----------


def test_all_errors_pages_when_burn_is_above_page_threshold():
    # Target 0.99 => budget 0.01; all errors => burn 100 >= 14.4.
    lines = [_line(float(t), status=500) for t in range(10)]
    result = analyze_lines(lines, slo_target=0.99)
    alerts = evaluate_alerts(result.store, now=9.0)
    assert len(alerts) == 1
    assert alerts[0].severity == "page"
    assert alerts[0].burn_5m == pytest.approx(100.0)


def test_ticket_when_long_windows_burn_but_short_window_does_not():
    store = SlidingWindowStore(slo_target=0.99)
    now = 20000.0
    # Errors only in 1h..6h ago: 1 error in 10 requests => burn 10 in 1h and 6h.
    for i in range(10):
        store.add(Sample(now - 1000.0 + i, "api", "/a", 1.0, i == 0))
    # Clean traffic in the last 5 minutes keeps 5m burn at zero.
    for i in range(5):
        store.add(Sample(now - 10.0 + i, "api", "/a", 1.0, False))
    alert = evaluate_alerts(store, now=now)[0]
    assert alert.burn_5m == 0.0
    # 1h and 6h hold 15 requests with 1 error: error rate 1/15, burn (1/15)/0.01.
    assert alert.burn_1h == pytest.approx((1 / 15) / 0.01)
    assert alert.burn_6h == pytest.approx((1 / 15) / 0.01)
    assert alert.severity == "ticket"


def test_ok_when_no_errors_and_thresholds_are_exact():
    assert PAGE_BURN_RATE == 14.4
    assert TICKET_BURN_RATE == 6.0
    lines = [_line(float(t)) for t in range(20)]
    alerts = evaluate_alerts(analyze_lines(lines).store, now=19.0)
    assert alerts[0].severity == "ok"
    assert alerts[0].burn_6h == 0.0


# ---------- deterministic reports ----------


def test_reports_are_deterministic_and_sorted():
    lines = [
        _line(1.0, service="web", route="/b"),
        _line(2.0, status=500, service="api", route="/a"),
        "garbage",
        _line(3.0, latency=40.0, service="api", route="/a"),
    ]
    first = analyze_lines(lines)
    second = analyze_lines(lines)
    assert render_markdown(first, now=3.0) == render_markdown(second, now=3.0)
    assert render_json(first, now=3.0) == render_json(second, now=3.0)

    digest = json.loads(render_json(first, now=3.0))
    assert [(a["service"], a["route"]) for a in digest["alerts"]] == [("api", "/a"), ("web", "/b")]
    assert digest["malformed_count"] == 1
    assert digest["accepted"] == 3
    assert digest["routes"][0]["windows"]["5m"]["total"] == 2
    assert digest["routes"][0]["windows"]["5m"]["p99_ms"] == 40.0


def test_markdown_reports_malformed_lines_section():
    result = analyze_lines(["oops", _line(1.0)])
    text = render_markdown(result, now=1.0)
    assert "## Malformed lines" in text
    assert "- line 1:" in text
