"""Tests for the SLO window store and the JSONL log analyzer."""

from __future__ import annotations

import json

import pytest

from repo_ready.slo_log_analyzer_l23_b03 import (
    PAGE_BURN_RATE,
    TICKET_BURN_RATE,
    analyze_lines,
    build_digest,
    evaluate_alerts,
    parse_line,
)
from repo_ready.slo_windows_l23_b03 import WindowStore, nearest_rank


def _line(ts: float, status: int = 200, latency: float = 10.0,
          service: str = "api", route: str = "/a") -> str:
    return json.dumps(
        {"ts": ts, "service": service, "route": route,
         "latency_ms": latency, "status": status}
    )


# ---- nearest-rank percentiles -------------------------------------------

def test_nearest_rank_small_list_exact() -> None:
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    # p50: ceil(0.5 * 5) = 3 -> 30; p95 and p99: ceil(4.75) = ceil(4.95) = 5 -> 50.
    assert nearest_rank(values, 50) == 30.0
    assert nearest_rank(values, 95) == 50.0
    assert nearest_rank(values, 99) == 50.0


def test_nearest_rank_hundred_values() -> None:
    values = [float(v) for v in range(1, 101)]
    assert nearest_rank(values, 50) == 50.0
    assert nearest_rank(values, 95) == 95.0
    assert nearest_rank(values, 99) == 99.0


def test_nearest_rank_single_and_empty() -> None:
    assert nearest_rank([7.0], 99) == 7.0
    assert nearest_rank([], 50) is None


@pytest.mark.parametrize("bad", [0, -1, 100.5, float("nan")])
def test_nearest_rank_rejects_bad_percentile(bad: float) -> None:
    with pytest.raises(ValueError):
        nearest_rank([1.0], bad)


# ---- window store --------------------------------------------------------

def test_window_membership_is_half_open() -> None:
    store = WindowStore(slo_target=0.999)
    store.add(700, 1.0, True)   # exactly now - 300: outside the 5m window
    store.add(701, 1.0, True)   # inside
    store.add(1000, 1.0, False)  # exactly now: inside
    stats = store.window_stats("5m", now=1000)
    assert stats.total == 2
    assert stats.errors == 1


def test_burn_rate_and_error_rate() -> None:
    store = WindowStore(slo_target=0.999)
    for i in range(10):
        store.add(900 + i, float(i + 1), i != 0)  # one error out of ten
    stats = store.window_stats("5m", now=1000)
    assert stats.total == 10
    assert stats.errors == 1
    assert stats.error_rate == pytest.approx(0.1)
    # budget = 1 - 0.999 = 0.001, so burn = 0.1 / 0.001 = 100.
    assert stats.burn_rate == pytest.approx(100.0)
    assert stats.p50 == 5.0
    assert stats.p95 == 10.0
    assert stats.p99 == 10.0


def test_zero_traffic_window_has_no_division_error() -> None:
    store = WindowStore()
    stats = store.window_stats("6h", now=1000)
    assert stats.total == 0
    assert stats.error_rate == 0.0
    assert stats.burn_rate == 0.0
    assert stats.p50 is None and stats.p95 is None and stats.p99 is None


def test_out_of_order_within_lateness_is_kept() -> None:
    store = WindowStore(lateness_seconds=10)
    assert store.add(100, 1.0, True)
    assert store.add(95, 2.0, True)   # 5s late, within 10s horizon
    assert store.add(90, 3.0, True)   # exactly at the horizon edge
    assert not store.add(89, 4.0, True)  # 11s late: dropped
    assert store.late_dropped == 1
    assert len(store) == 3
    assert store.newest == 100


def test_store_rejects_bad_configuration_and_inputs() -> None:
    with pytest.raises(ValueError):
        WindowStore(slo_target=1.0)
    with pytest.raises(ValueError):
        WindowStore(lateness_seconds=-1)
    store = WindowStore()
    with pytest.raises(ValueError):
        store.add(1.0, -5.0, True)
    with pytest.raises(ValueError):
        store.add(1.0, 5.0, "yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        store.window_stats("2h", now=1.0)


# ---- line parsing and ingestion -----------------------------------------

def test_parse_line_normalises_fields() -> None:
    record = parse_line(_line(5, status=503, service=" api ", route=" /b "))
    assert record == {"ts": 5.0, "service": "api", "route": "/b",
                      "latency_ms": 10.0, "ok": False}


@pytest.mark.parametrize(
    "line",
    [
        "not json",
        "[1, 2]",
        json.dumps({"ts": 1, "service": "api", "route": "/a", "latency_ms": 1}),
        json.dumps({"ts": "1", "service": "api", "route": "/a",
                    "latency_ms": 1, "status": 200}),
        json.dumps({"ts": 1, "service": "", "route": "/a",
                    "latency_ms": 1, "status": 200}),
        json.dumps({"ts": 1, "service": "api", "route": "/a",
                    "latency_ms": -1, "status": 200}),
        json.dumps({"ts": 1, "service": "api", "route": "/a",
                    "latency_ms": 1, "status": True}),
    ],
)
def test_parse_line_rejects_malformed(line: str) -> None:
    assert parse_line(line) is None


def test_analyze_counts_malformed_and_groups_routes() -> None:
    lines = [
        _line(1, service="api", route="/a"),
        "",
        "{broken",
        _line(2, status=500, service="api", route="/b"),
        _line(3, service="web", route="/a"),
    ]
    result = analyze_lines(lines)
    assert result.lines == 4
    assert result.accepted == 3
    assert result.malformed == 1
    assert sorted(result.stores) == [("api", "/a"), ("api", "/b"), ("web", "/a")]


def test_analyze_counts_late_records() -> None:
    lines = [_line(1000), _line(100)]
    result = analyze_lines(lines, lateness_seconds=10)
    assert result.late_dropped == 1
    assert result.accepted == 1


# ---- alerts --------------------------------------------------------------

def test_page_and_ticket_alerts_fire_on_full_outage() -> None:
    # Every request fails, so the burn rate is 1 / 0.001 = 1000 in each window.
    lines = [_line(ts, status=500) for ts in range(900, 1000)]
    result = analyze_lines(lines, slo_target=0.999)
    alerts = evaluate_alerts(result, now=1000)
    assert [(a.severity, a.windows) for a in alerts] == [
        ("page", ("5m", "1h")),
        ("ticket", ("1h", "6h")),
    ]
    assert alerts[0].burn_rates == (pytest.approx(1000.0), pytest.approx(1000.0))


def test_no_alert_below_thresholds() -> None:
    # 1 error in 1000 requests is a burn rate of exactly 1.0, below both thresholds.
    lines = [_line(900 + (i % 100), status=500 if i == 0 else 200) for i in range(1000)]
    # Timestamps cycle, so the horizon must cover the 100s cycle to keep all 1000.
    result = analyze_lines(lines, slo_target=0.999, lateness_seconds=100)
    assert result.accepted == 1000
    assert result.late_dropped == 0
    assert evaluate_alerts(result, now=1000) == []
    assert PAGE_BURN_RATE > TICKET_BURN_RATE


def test_no_alert_for_zero_traffic() -> None:
    result = analyze_lines([])
    assert evaluate_alerts(result, now=1000) == []


# ---- digest --------------------------------------------------------------

def test_digest_is_deterministic_in_both_formats() -> None:
    lines = [_line(ts, status=500 if ts % 2 else 200) for ts in range(900, 1000)]
    result = analyze_lines(lines)
    md_one = build_digest(result, now=1000, fmt="markdown")
    md_two = build_digest(analyze_lines(lines), now=1000, fmt="markdown")
    assert md_one == md_two
    assert md_one.startswith("# SLO incident digest\n")
    js_one = build_digest(result, now=1000, fmt="json")
    assert js_one == build_digest(analyze_lines(lines), now=1000, fmt="json")
    payload = json.loads(js_one)
    assert payload["accepted"] == 100
    assert payload["groups"][0]["service"] == "api"


def test_digest_rejects_unknown_format() -> None:
    with pytest.raises(ValueError):
        build_digest(analyze_lines([]), now=1000, fmt="xml")
