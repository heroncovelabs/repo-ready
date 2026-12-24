import json

import pytest

from repo_ready.slo_log_analyzer_l23_d03 import AlertPolicy, LogAnalyzer
from repo_ready.slo_windows_l23_d03 import WindowAggregator, burn_rate, nearest_rank

T0 = 1_700_000_000


def record(ts, service="api", route="/users", latency_ms=10, status=200):
    return json.dumps(
        {"ts": ts, "service": service, "route": route, "latency_ms": latency_ms, "status": status}
    )


def traffic(start, end, step, error_every=0, **fields):
    """One record every ``step`` seconds in [start, end); every Nth is a 500."""
    lines = []
    for index, ts in enumerate(range(start, end, step)):
        status = 500 if error_every and index % error_every == 0 else 200
        lines.append(record(ts, status=status, **fields))
    return lines


def test_nearest_rank_is_exact_observed_value():
    values = list(range(100, 0, -1))
    assert nearest_rank(values, 50) == 50
    assert nearest_rank(values, 95) == 95
    assert nearest_rank(values, 99) == 99
    assert nearest_rank([5, 1, 3], 50) == 3
    assert nearest_rank([5, 1, 3], 0) == 1
    assert nearest_rank([7.5], 99) == 7.5
    assert nearest_rank([], 50) is None
    with pytest.raises(ValueError):
        nearest_rank([1], 101)


def test_burn_rate_against_error_budget():
    assert burn_rate(10, 1000, 0.999) == pytest.approx(10.0)
    assert burn_rate(1, 4, 0.75) == 1.0
    assert burn_rate(0, 0, 0.999) == 0.0
    with pytest.raises(ValueError):
        burn_rate(1, 10, 1.0)


def test_window_bounds_are_half_open():
    aggregator = WindowAggregator()
    aggregator.add(T0 - 300, 1, True)
    aggregator.add(T0 - 299, 2, False)
    aggregator.add(T0, 3, False)
    aggregator.add(T0 + 1, 4, True)
    stats = aggregator.stats("5m", T0, 0.9)
    assert (stats.total, stats.errors, stats.p50, stats.p99) == (2, 0, 2, 3)
    assert aggregator.stats("1h", T0, 0.9).total == 3


def test_zero_traffic_window_reports_no_division_error():
    analyzer = LogAnalyzer()
    analyzer.ingest([record(T0, route="/idle", status=500), record(T0 + 7200, route="/busy")])
    idle = next(group for group in analyzer.digest().groups if group.route == "/idle")
    by_window = {stats.window: stats for stats in idle.windows}
    for name in ("5m", "1h"):
        stats = by_window[name]
        assert (stats.total, stats.errors, stats.error_rate, stats.burn_rate) == (0, 0, 0.0, 0.0)
        assert (stats.p50, stats.p95, stats.p99) == (None, None, None)
    assert by_window["6h"].total == 1
    assert by_window["6h"].burn_rate == pytest.approx(1000.0)


def test_empty_analyzer_digest():
    digest = LogAnalyzer().digest()
    assert digest.generated_at is None
    assert digest.groups == () and digest.alerts == ()
    assert "No alerts firing." in digest.to_markdown()


def test_out_of_order_events_within_lateness_are_accepted():
    analyzer = LogAnalyzer(lateness_s=30)
    analyzer.ingest(
        [
            record(T0 + 100, latency_ms=30),
            record(T0 + 80, latency_ms=10),
            record(T0 + 70, latency_ms=20),
            record(T0 + 69, latency_ms=99),
        ]
    )
    assert analyzer.accepted == 3
    assert analyzer.late_dropped == 1
    five_minutes = analyzer.digest().groups[0].windows[0]
    assert (five_minutes.total, five_minutes.p50, five_minutes.p99) == (3, 20, 30)


def test_zero_lateness_drops_any_older_event():
    analyzer = LogAnalyzer(lateness_s=0)
    analyzer.ingest([record(T0), record(T0), record(T0 - 1)])
    assert (analyzer.accepted, analyzer.late_dropped) == (2, 1)
    with pytest.raises(ValueError):
        LogAnalyzer(lateness_s=-1)


def test_malformed_lines_are_counted_not_raised():
    analyzer = LogAnalyzer()
    analyzer.ingest(
        [
            "{not json",
            "[1, 2]",
            "",
            "   ",
            json.dumps({"ts": T0, "service": "api"}),
            record(T0, service=""),
            record(T0, route=7),
            record(T0, latency_ms=-1),
            record(T0, latency_ms="fast"),
            record(T0, status="500"),
            record(T0, status=True),
            record("yesterday"),
            record(None),
            record(T0),
        ]
    )
    assert analyzer.accepted == 1
    assert analyzer.digest().malformed == {
        "invalid_group": 2,
        "invalid_json": 1,
        "invalid_latency": 2,
        "invalid_status": 2,
        "invalid_timestamp": 2,
        "missing_field": 1,
        "not_an_object": 1,
    }


def test_iso_timestamps_match_epoch_seconds():
    analyzer = LogAnalyzer()
    analyzer.ingest([record("2023-11-14T22:13:20Z"), record("2023-11-14T22:13:20")])
    assert analyzer.digest().generated_at == T0


def test_page_alert_when_both_short_and_long_windows_burn_fast():
    analyzer = LogAnalyzer(slo_target=0.999)
    # 1 error in 50 requests: burn rate 20 across every window.
    analyzer.ingest(traffic(T0, T0 + 3600, 6, error_every=50))
    (alert,) = analyzer.digest().alerts
    assert (alert.severity, alert.long_window, alert.short_window) == ("page", "1h", "5m")
    assert alert.long_burn_rate == pytest.approx(20.0)
    assert alert.short_burn_rate == pytest.approx(20.0)


def test_ticket_alert_for_slow_burn():
    analyzer = LogAnalyzer(slo_target=0.999)
    # 1 error in 100 requests: burn rate 10, below page but above ticket.
    analyzer.ingest(traffic(T0, T0 + 3600, 6, error_every=100))
    (alert,) = analyzer.digest().alerts
    assert (alert.severity, alert.long_window, alert.short_window) == ("ticket", "6h", "1h")
    assert alert.long_burn_rate == pytest.approx(10.0)


def test_recovered_short_window_suppresses_page():
    analyzer = LogAnalyzer(slo_target=0.999)
    # Heavy errors for 50 minutes, then 10 clean minutes.
    analyzer.ingest(traffic(T0, T0 + 3000, 6, error_every=10))
    analyzer.ingest(traffic(T0 + 3000, T0 + 3600, 6))
    digest = analyzer.digest()
    (alert,) = digest.alerts
    assert alert.severity == "ticket"
    five_minutes, one_hour, _ = digest.groups[0].windows
    assert five_minutes.burn_rate == 0.0
    assert one_hour.burn_rate >= 14.4


def test_burn_rate_threshold_is_inclusive():
    policies = (AlertPolicy("page", long_window="1h", short_window="5m", threshold=4.0),)
    at_threshold = LogAnalyzer(slo_target=0.75, policies=policies)
    at_threshold.ingest([record(T0, status=500)])
    assert [alert.severity for alert in at_threshold.digest().alerts] == ["page"]

    below = LogAnalyzer(slo_target=0.75, policies=policies)
    below.ingest([record(T0, status=500), record(T0, status=500), record(T0, status=500), record(T0)])
    assert below.digest().alerts == ()


def test_groups_are_tracked_per_service_and_route():
    analyzer = LogAnalyzer()
    analyzer.ingest(
        [
            record(T0, service="web", route="/", status=500),
            record(T0, service="api", route="/b"),
            record(T0, service="api", route="/a"),
            record(T0, service="api", route="/a", status=503),
        ]
    )
    digest = analyzer.digest()
    assert [(group.service, group.route) for group in digest.groups] == [
        ("api", "/a"),
        ("api", "/b"),
        ("web", "/"),
    ]
    assert [group.windows[0].errors for group in digest.groups] == [1, 0, 1]
    assert [(alert.service, alert.route) for alert in digest.alerts] == [("api", "/a"), ("web", "/")]


def test_events_older_than_longest_window_are_evicted():
    analyzer = LogAnalyzer()
    analyzer.ingest([record(T0), record(T0 + 1), record(T0 + 21601)])
    digest = analyzer.digest()
    assert digest.groups[0].windows[-1].total == 1
    assert len(analyzer._groups[("api", "/users")]) == 1


def test_report_output_is_deterministic():
    lines = [
        record(T0, service="api", route="/a", latency_ms=12, status=500),
        record(T0 + 5, service="api", route="/a", latency_ms=8),
        record(T0 + 2, service="web", route="/", latency_ms=40),
        "garbage",
    ]
    first, second = LogAnalyzer(lateness_s=10), LogAnalyzer(lateness_s=10)
    first.ingest(lines)
    second.ingest(reversed(lines))
    assert first.digest().to_json() == second.digest().to_json()
    assert first.digest().to_markdown() == second.digest().to_markdown()

    payload = json.loads(first.digest().to_json())
    assert payload["generated_at"] == T0 + 5
    assert payload["malformed"] == {"invalid_json": 1}
    assert [alert["severity"] for alert in payload["alerts"]] == ["page"]

    assert first.digest().to_markdown() == (
        "# SLO incident digest\n"
        "\n"
        "- Generated at: 2023-11-14T22:13:25+00:00\n"
        "- SLO target: 0.999\n"
        "- Accepted records: 3\n"
        "- Late records dropped: 0\n"
        "- Malformed records: 1\n"
        "  - invalid_json: 1\n"
        "\n"
        "## Alerts\n"
        "\n"
        "| Severity | Service | Route | Windows | Burn rates | Threshold |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        "| page | api | /a | 1h/5m | 500.00/500.00 | 14.4 |\n"
        "\n"
        "## Windows\n"
        "\n"
        "| Service | Route | Window | Requests | Errors | Burn rate | p50 | p95 | p99 |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| api | /a | 5m | 2 | 1 | 500.00 | 8 | 12 | 12 |\n"
        "| api | /a | 1h | 2 | 1 | 500.00 | 8 | 12 | 12 |\n"
        "| api | /a | 6h | 2 | 1 | 500.00 | 8 | 12 | 12 |\n"
        "| web | / | 5m | 1 | 0 | 0.00 | 40 | 40 | 40 |\n"
        "| web | / | 1h | 1 | 0 | 0.00 | 40 | 40 | 40 |\n"
        "| web | / | 6h | 1 | 0 | 0.00 | 40 | 40 | 40 |\n"
    )
