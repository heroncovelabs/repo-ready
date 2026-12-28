"""Unit tests for repo_ready.d28a_queue_depth_060."""

from __future__ import annotations

import pytest

from repo_ready.d28a_queue_depth_060 import (
    DEFAULT_STARVATION_SECONDS,
    QueueReport,
    TierConfig,
    parse_tier,
    simulate_queues,
)


def _tier(name: str = "high", weight: int = 1, capacity: int = 10) -> TierConfig:
    return TierConfig(name=name, weight=weight, capacity=capacity)


# --- TierConfig validation -------------------------------------------------


def test_tier_config_accepts_valid_values() -> None:
    config = TierConfig(name="gold", weight=3, capacity=5)
    assert (config.name, config.weight, config.capacity) == ("gold", 3, 5)


@pytest.mark.parametrize("name", ["", "   "])
def test_tier_config_rejects_blank_name(name: str) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        TierConfig(name=name, weight=1, capacity=1)


def test_tier_config_rejects_non_string_name() -> None:
    with pytest.raises(TypeError, match="tier name must be a str"):
        TierConfig(name=1, weight=1, capacity=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("weight", [0, -1])
def test_tier_config_rejects_weight_below_one(weight: int) -> None:
    with pytest.raises(ValueError, match="weight must be >= 1"):
        TierConfig(name="a", weight=weight, capacity=1)


@pytest.mark.parametrize("capacity", [0, -5])
def test_tier_config_rejects_capacity_below_one(capacity: int) -> None:
    with pytest.raises(ValueError, match="capacity must be >= 1"):
        TierConfig(name="a", weight=1, capacity=capacity)


@pytest.mark.parametrize("value", [True, 1.0, "2", None])
def test_tier_config_rejects_non_int_weight(value: object) -> None:
    with pytest.raises(TypeError, match="weight must be an int"):
        TierConfig(name="a", weight=value, capacity=1)  # type: ignore[arg-type]


def test_tier_config_rejects_bool_capacity() -> None:
    with pytest.raises(TypeError, match="capacity must be an int"):
        TierConfig(name="a", weight=1, capacity=True)  # type: ignore[arg-type]


# --- parse_tier ------------------------------------------------------------


def test_parse_tier_reads_mapping() -> None:
    assert parse_tier({"name": "b", "weight": 2, "capacity": 4}) == TierConfig("b", 2, 4)


def test_parse_tier_rejects_non_mapping() -> None:
    with pytest.raises(TypeError, match="must be a mapping"):
        parse_tier(["b", 2, 4])  # type: ignore[arg-type]


def test_parse_tier_reports_missing_keys() -> None:
    with pytest.raises(ValueError, match="missing keys: capacity, weight"):
        parse_tier({"name": "b"})


def test_parse_tier_reports_unknown_keys() -> None:
    with pytest.raises(ValueError, match="unknown keys: extra"):
        parse_tier({"name": "b", "weight": 1, "capacity": 1, "extra": 0})


# --- simulate_queues: happy paths ------------------------------------------


def test_empty_input_gives_empty_report() -> None:
    report = simulate_queues([], service_rate=2.0)
    assert report == QueueReport(tiers=(), total_depth=0, drain_seconds=0.0, starved_tiers=())


def test_all_empty_tiers_drain_instantly() -> None:
    report = simulate_queues([_tier("a"), _tier("b")], service_rate=1.0)
    assert report.total_depth == 0
    assert report.drain_seconds == 0.0
    assert report.starved_tiers == ()
    assert [t.drain_seconds for t in report.tiers] == [0.0, 0.0]
    assert all(not t.starved for t in report.tiers)


def test_tiers_are_reported_sorted_by_name() -> None:
    report = simulate_queues(
        [_tier("zeta"), _tier("alpha"), _tier("mid")], service_rate=1.0
    )
    assert [t.name for t in report.tiers] == ["alpha", "mid", "zeta"]


def test_shares_are_proportional_to_weight() -> None:
    report = simulate_queues(
        [_tier("a", weight=1), _tier("b", weight=3)], service_rate=1.0
    )
    shares = {t.name: t.share for t in report.tiers}
    assert shares == pytest.approx({"a": 0.25, "b": 0.75})


def test_drain_time_splits_server_by_weight_among_active_tiers() -> None:
    report = simulate_queues(
        [_tier("a", weight=1, capacity=100), _tier("b", weight=3, capacity=100)],
        {"a": 10, "b": 30},
        service_rate=4.0,
    )
    by_name = {t.name: t for t in report.tiers}
    # a gets 4 * 1/4 = 1 item/s -> 10 s; b gets 4 * 3/4 = 3 items/s -> 10 s.
    assert by_name["a"].drain_seconds == pytest.approx(10.0)
    assert by_name["b"].drain_seconds == pytest.approx(10.0)
    assert report.total_depth == 40
    assert report.drain_seconds == pytest.approx(10.0)


def test_empty_tier_does_not_take_share_from_active_tiers() -> None:
    report = simulate_queues(
        [_tier("a", weight=1), _tier("b", weight=9)],
        {"a": 5},
        service_rate=1.0,
    )
    by_name = {t.name: t for t in report.tiers}
    # Only "a" is active, so it gets the whole server.
    assert by_name["a"].drain_seconds == pytest.approx(5.0)
    assert by_name["b"].drain_seconds == 0.0
    # Shares still reflect configured weights.
    assert by_name["a"].share == pytest.approx(0.1)


def test_starved_tier_is_flagged_when_drain_exceeds_threshold() -> None:
    report = simulate_queues(
        [_tier("fast", weight=99), _tier("slow", weight=1, capacity=100)],
        {"fast": 1, "slow": 100},
        service_rate=10.0,
        starvation_seconds=50.0,
    )
    by_name = {t.name: t for t in report.tiers}
    # slow gets 10 * 1/100 = 0.1 items/s -> 1000 s, above the 50 s threshold.
    assert by_name["slow"].starved is True
    assert by_name["fast"].starved is False
    assert report.starved_tiers == ("slow",)


def test_drain_exactly_at_threshold_is_not_starved() -> None:
    report = simulate_queues(
        [_tier("a")], {"a": 10}, service_rate=1.0, starvation_seconds=10.0
    )
    assert report.tiers[0].drain_seconds == pytest.approx(10.0)
    assert report.tiers[0].starved is False
    assert report.starved_tiers == ()


def test_default_starvation_threshold_is_used() -> None:
    report = simulate_queues([_tier("a", capacity=100)], {"a": 61}, service_rate=1.0)
    assert DEFAULT_STARVATION_SECONDS == 60.0
    assert report.starved_tiers == ("a",)


def test_full_tier_at_capacity_is_accepted() -> None:
    report = simulate_queues([_tier("a", capacity=4)], {"a": 4}, service_rate=2.0)
    assert report.tiers[0].depth == 4
    assert report.tiers[0].capacity == 4
    assert report.tiers[0].drain_seconds == pytest.approx(2.0)


def test_accepts_mapping_records_and_tier_configs_mixed() -> None:
    report = simulate_queues(
        [{"name": "a", "weight": 1, "capacity": 2}, TierConfig("b", 1, 2)],
        {"b": 1},
        service_rate=1.0,
    )
    assert [t.name for t in report.tiers] == ["a", "b"]
    assert report.total_depth == 1


def test_accepts_any_iterable_of_tiers() -> None:
    tiers = (_tier(name) for name in ["x", "y"])
    report = simulate_queues(tiers, service_rate=1.0)
    assert [t.name for t in report.tiers] == ["x", "y"]


def test_integer_service_rate_and_threshold_are_accepted() -> None:
    report = simulate_queues([_tier("a")], {"a": 3}, service_rate=3, starvation_seconds=0)
    assert report.drain_seconds == pytest.approx(1.0)
    assert report.starved_tiers == ("a",)


def test_zero_threshold_flags_any_non_empty_tier() -> None:
    report = simulate_queues([_tier("a"), _tier("b")], {"a": 1}, service_rate=1.0, starvation_seconds=0.0)
    assert report.starved_tiers == ("a",)


def test_output_is_deterministic() -> None:
    args = ([_tier("b", weight=2), _tier("a", weight=5)], {"a": 3, "b": 7})
    first = simulate_queues(*args, service_rate=2.5)
    second = simulate_queues(*args, service_rate=2.5)
    assert first == second


# --- simulate_queues: error paths ------------------------------------------


def test_rejects_tier_that_is_not_config_or_mapping() -> None:
    with pytest.raises(TypeError, match="tier must be a TierConfig or mapping"):
        simulate_queues(["a"], service_rate=1.0)  # type: ignore[list-item]


def test_rejects_malformed_mapping_tier() -> None:
    with pytest.raises(ValueError, match="missing keys"):
        simulate_queues([{"name": "a"}], service_rate=1.0)  # type: ignore[list-item]


def test_rejects_duplicate_tier_names() -> None:
    with pytest.raises(ValueError, match="duplicate tier names: a"):
        simulate_queues([_tier("a"), _tier("a")], service_rate=1.0)


@pytest.mark.parametrize("rate", [0, 0.0, -1.0, float("nan"), float("inf")])
def test_rejects_non_positive_or_non_finite_service_rate(rate: float) -> None:
    with pytest.raises(ValueError, match="service_rate must be a finite number > 0"):
        simulate_queues([_tier("a")], service_rate=rate)


@pytest.mark.parametrize("rate", ["1", None, True])
def test_rejects_non_numeric_service_rate(rate: object) -> None:
    with pytest.raises(TypeError, match="service_rate must be a number"):
        simulate_queues([_tier("a")], service_rate=rate)  # type: ignore[arg-type]


@pytest.mark.parametrize("threshold", [-1.0, float("nan"), float("inf")])
def test_rejects_invalid_starvation_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="starvation_seconds must be a finite number >= 0"):
        simulate_queues([_tier("a")], service_rate=1.0, starvation_seconds=threshold)


def test_rejects_non_numeric_starvation_threshold() -> None:
    with pytest.raises(TypeError, match="starvation_seconds must be a number"):
        simulate_queues([_tier("a")], service_rate=1.0, starvation_seconds="60")  # type: ignore[arg-type]


def test_rejects_depths_that_are_not_a_mapping() -> None:
    with pytest.raises(TypeError, match="depths must be a mapping"):
        simulate_queues([_tier("a")], [1], service_rate=1.0)  # type: ignore[arg-type]


def test_rejects_depth_for_unknown_tier() -> None:
    with pytest.raises(ValueError, match="unknown tiers: ghost"):
        simulate_queues([_tier("a")], {"ghost": 1}, service_rate=1.0)


@pytest.mark.parametrize("depth", [-1, 11])
def test_rejects_depth_outside_bounds(depth: int) -> None:
    with pytest.raises(ValueError, match="must be within 0..10"):
        simulate_queues([_tier("a", capacity=10)], {"a": depth}, service_rate=1.0)


@pytest.mark.parametrize("depth", [1.5, "2", None, True])
def test_rejects_non_int_depth(depth: object) -> None:
    with pytest.raises(TypeError, match="depth for tier 'a' must be an int"):
        simulate_queues([_tier("a")], {"a": depth}, service_rate=1.0)  # type: ignore[dict-item]
