import json
import math

import pytest

from repo_ready.slo_log_analyzer_l23_b03 import (
    PAGE_BURN_RATE,
    TICKET_BURN_RATE,
    RecordError,
    SloLogAnalyzer,
    parse_record,
)
from repo_ready.slo_windows_l23_b03 import (
    MAX_WINDOW_SECONDS,
    SlidingWindowAggregator,
    burn_rate,
    nearest_rank,
)


def _line(ts, status=200, latency=10, service="api", route="/x"):
    return json.dumps(
        {"service": service, "route": route, "ts": ts, "latency_ms": latency, "status": status}
    )


# ---------- nearest rank and burn rate ----------

def test_nearest_rank_exact_values():
    values = [1.0, 2.0, 3.0, 4.0]
    assert nearest_rank(values, 50) == 2.0
    assert nearest_rank(values, 95) == 4.0
    assert nearest_rank(values, 25) == 1.0
    assert nearest_rank(values, 100) == 4.0


def test_nearest_rank_hundred_values():
    values = [float(i) for i in range(1, 101)]
    assert nearest_rank(values, 50) == 50.0
    assert nearest_rank(values, 95) == 95.0
    assert nearest_rank(values, 99) == 99.0


def test_nearest_rank_empty_and_bad_percentile():
    assert nearest_rank([], 50) is None
    with pytest.raises(ValueError):
        nearest_rank([1.0], 0)
    with pytest.raises(ValueError):
        nearest_rank([1.0], 101)


def test_burn_rate_thresholds():
    assert burn_rate(0.01, 0.99) == pytest.approx(1.0)
    assert burn_rate(0.0, 0.99) == 0.0
    assert burn_rate(0.06, 0.99) == pytest.approx(6.0)
    with pytest.raises(ValueError):
        burn_rate(1.5, 0.99)
    with pytest.raises(ValueError):
        burn_rate(0.1, 1.0)


# ---------- sliding window aggregation ----------

def test_window_stats_exact():
    agg = SlidingWindowAggregator()
    agg.add(800, 500.0, True)   # outside 5m window ending at 1200
    agg.add(1000, 10.0)
    agg.add(1100, 20.0, True)
    agg.add(1200, 30.0)
    stats = agg.stats(300, 0.99, now=1200)
    assert stats.total == 3
    assert stats.errors == 1
    assert stats.error_rate == pytest.approx(1 / 3)
    assert stats.burn_rate == pytest.approx(33.333333, rel=1e-5)
    assert stats.p50 == 20.0
    assert stats.p95 == 30.0
    assert stats.p99 == 30.0


def test_window_boundary_is_half_open():
    agg = SlidingWindowAggregator()
    agg.add(900, 1.0)
    agg.add(1200, 2.0)
    # (900, 1200] excludes the event at exactly 900.
    stats = agg.stats(300, 0.99, now=1200)
    assert stats.total == 1
    assert stats.p50 == 2.0


def test_zero_traffic_window_has_no_division_error():
    agg = SlidingWindowAggregator()
    stats = agg.stats(300, 0.999, now=5000)
    assert stats.total == 0
    assert stats.errors == 0
    assert stats.error_rate == 0.0
    assert stats.burn_rate == 0.0
    assert stats.p50 is None
    assert stats.p95 is None
    assert stats.p99 is None


def test_out_of_order_within_lateness_is_kept():
    agg = SlidingWindowAggregator(lateness_seconds=100)
    assert agg.add(1000, 1.0)
    assert agg.add(950, 2.0)
    assert agg.add(900, 3.0)
    stats = agg.stats(300, 0.99, now=1000)
    assert stats.total == 3
    assert stats.p50 == 2.0


def test_event_older_than_lateness_horizon_is_refused():
    agg = SlidingWindowAggregator(lateness_seconds=100)
    agg.add(1000, 1.0)
    assert agg.add(899, 5.0) is False
    assert len(agg) == 1
    assert agg.latest == 1000


def test_invalid_window_and_inputs_raise():
    agg = SlidingWindowAggregator()
    with pytest.raises(ValueError):
        agg.stats(0, 0.99)
    with pytest.raises(ValueError):
        agg.stats(MAX_WINDOW_SECONDS + 1, 0.99)
    with pytest.raises(TypeError):
        agg.stats(300.0, 0.99)
    with pytest.raises(ValueError):
        agg.stats(300, 0.0)
    with pytest.raises(ValueError):
        agg.add(1.0, -1.0)
    with pytest.raises(ValueError):
        agg.add(math.inf, 1.0)
    with pytest.raises(ValueError):
        SlidingWindowAggregator(lateness_seconds=-1)


# ---------- JSONL parsing ----------

def test_parse_valid_record():
    rec = parse_record(_line(12.5, status=503, latency=40, service="pay", route="/charge"))
    assert rec.service == "pay"
    assert rec.route == "/charge"
    assert rec.timestamp == 12.5
    assert rec.latency_ms == 40.0
    assert rec.is_error is True


@pytest.mark.parametrize(
    "line",
    [
        "not json",
        "[1, 2]",
        json.dumps({"service": "a", "route": "/x", "ts": 1, "latency_ms": 1}),
        _line(1, status=700),
        _line(1, status=True),
        _line(1, latency=-1),
        _line(True),
        json.dumps({"service": " ", "route": "/x", "ts": 1, "latency_ms": 1, "status": 200}),
    ],
)
def test_parse_record_rejects_malformed(line):
    with pytest.raises(RecordError):
        parse_record(line)


# ---------- analyzer ingestion ----------

def test_malformed_and_blank_lines_are_counted_not_fatal():
    analyzer = SloLogAnalyzer()
    lines = [
        "not json",
        "[1, 2]",
        json.dumps({"service": "a", "route": "/x", "ts": 1, "latency_ms": 1}),
        _line(1, status=700),
        _line(1, latency=-1),
        _line(True),
        "",
        "   ",
        _line(1, latency=5),
    ]
    accepted = analyzer.ingest(lines)
    assert accepted == 1
    assert analyzer.accepted == 1
    assert analyzer.malformed == 6
    assert analyzer.blank == 2
    assert sum(analyzer.malformed_reasons.values()) == 6
    assert analyzer.malformed_reasons["record must be a JSON object"] == 1


def test_late_records_are_counted_and_dropped():
    analyzer = SloLogAnalyzer(lateness_seconds=60)
    assert analyzer.ingest_line(_line(1000))
    assert analyzer.ingest_line(_line(950))
    assert not analyzer.ingest_line(_line(900))
    assert analyzer.late == 1
    assert analyzer.accepted == 2
    assert analyzer.latest == 1000


def test_groups_are_per_service_and_route():
    analyzer = SloLogAnalyzer()
    analyzer.ingest([_line(1, service="b", route="/y"), _line(2, service="a", route="/x")])
    assert analyzer.groups() == [("a", "/x"), ("b", "/y")]


def test_invalid_analyzer_configuration_raises():
    with pytest.raises(ValueError):
        SloLogAnalyzer(slo_target=1.0)
    with pytest.raises(ValueError):
        SloLogAnalyzer(lateness_seconds=-5)


# ---------- alerts ----------

def _build_analyzer():
    analyzer = SloLogAnalyzer(slo_target=0.99, lateness_seconds=60)
    lines = []
    # /page: 20 errors out of 100 at the latest time -> burn 20 on every window.
    for i in range(100):
        lines.append(_line(21000, status=500 if i < 20 else 200, route="/page"))
    # /ticket: 10% errors at ts 0 and at ts 20000 -> burn 10 on 1h and 6h, 0 on 5m.
    for ts in (0, 20000):
        for i in range(100):
            lines.append(_line(ts, status=500 if i < 10 else 200, route="/ticket"))
    # /ok: no errors.
    for i in range(100):
        lines.append(_line(21000, route="/ok"))
    analyzer.ingest(lines)
    return analyzer


def test_page_and_ticket_alerts_with_exact_burn_rates():
    analyzer = _build_analyzer()
    alerts = {(a.route): a for a in analyzer.evaluate()}
    assert set(alerts) == {"/page", "/ticket"}

    page = alerts["/page"]
    assert page.severity == "page"
    assert page.windows == ("5m", "1h")
    assert page.burn_rates[0] == pytest.approx(20.0)
    assert page.burn_rates[1] == pytest.approx(20.0)

    ticket = alerts["/ticket"]
    assert ticket.severity == "ticket"
    assert ticket.windows == ("1h", "6h")
    assert ticket.burn_rates[0] == pytest.approx(10.0)
    assert ticket.burn_rates[1] == pytest.approx(10.0)


def test_page_takes_precedence_over_ticket():
    assert PAGE_BURN_RATE > TICKET_BURN_RATE
    analyzer = SloLogAnalyzer(slo_target=0.99)
    # 20% errors -> burn 20 in every window: qualifies for both, reported as page.
    lines = [_line(500, status=500 if i < 20 else 200, route="/edge") for i in range(100)]
    analyzer.ingest(lines)
    alerts = analyzer.evaluate()
    assert len(alerts) == 1
    assert alerts[0].severity == "page"


def test_ticket_threshold_is_inclusive():
    # Target 0.9375 gives budget 0.0625 (exact in binary); 3/8 errors -> burn exactly 6.0.
    analyzer = SloLogAnalyzer(slo_target=0.9375)
    lines = [_line(500, status=500 if i < 3 else 200, route="/edge") for i in range(8)]
    analyzer.ingest(lines)
    alerts = analyzer.evaluate()
    assert len(alerts) == 1
    assert alerts[0].severity == "ticket"
    assert alerts[0].burn_rates == (6.0, 6.0)


def test_below_threshold_produces_no_alert():
    analyzer = SloLogAnalyzer(slo_target=0.99)
    lines = [_line(100, status=500 if i < 4 else 200, route="/calm") for i in range(100)]
    analyzer.ingest(lines)
    assert analyzer.evaluate() == []


def test_zero_traffic_group_stats_without_errors():
    analyzer = SloLogAnalyzer()
    analyzer.ingest([_line(0, route="/old")])
    analyzer.ingest([_line(100000, route="/busy")])
    stats = analyzer.window_stats("api", "/old")
    assert stats["5m"].total == 0
    assert stats["5m"].burn_rate == 0.0
    assert stats["5m"].p50 is None
    assert stats["6h"].total == 0


# ---------- digest ----------

def test_json_digest_is_deterministic_and_complete():
    first = _build_analyzer().digest("json")
    second = _build_analyzer().digest("json")
    assert first == second
    data = json.loads(first)
    assert data["accepted"] == 400
    assert data["malformed"] == 0
    severities = {a["route"]: a["severity"] for a in data["alerts"]}
    assert severities == {"/page": "page", "/ticket": "ticket"}
    assert [r["route"] for r in data["routes"]] == ["/ok", "/page", "/ticket"]


def test_markdown_digest_is_deterministic_and_lists_alerts():
    first = _build_analyzer().digest("markdown")
    second = _build_analyzer().digest("markdown")
    assert first == second
    assert first.startswith("# SLO incident digest")
    assert "| api | /page | page |" in first
    assert "| api | /ticket | ticket |" in first
    assert "### api /ok" in first


def test_digest_empty_analyzer_and_bad_format():
    analyzer = SloLogAnalyzer()
    assert "No alerts." in analyzer.digest("markdown")
    assert json.loads(analyzer.digest("json"))["alerts"] == []
    with pytest.raises(ValueError):
        analyzer.digest("yaml")
