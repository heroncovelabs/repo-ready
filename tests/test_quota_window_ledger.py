from __future__ import annotations

import dataclasses

import pytest

from repo_ready.quota_window_ledger import QuotaStatus, QuotaWindowLedger


def test_constructor_exposes_limit_and_window() -> None:
    ledger = QuotaWindowLedger(limit=3, window_seconds=60)
    assert ledger.limit == 3
    assert ledger.window_seconds == 60


def test_first_request_is_allowed_and_counted() -> None:
    ledger = QuotaWindowLedger(limit=3, window_seconds=60)
    status = ledger.record("tenant-a", 0)
    assert status == QuotaStatus(
        key="tenant-a",
        allowed=True,
        count=1,
        limit=3,
        remaining=2,
        window_index=0,
        window_start=0,
        window_end=60,
    )
    assert status.reset_at == 60


def test_requests_are_admitted_until_limit_then_denied() -> None:
    ledger = QuotaWindowLedger(limit=2, window_seconds=10)
    assert ledger.record("k", 1).allowed is True
    assert ledger.record("k", 2).allowed is True
    denied = ledger.record("k", 3)
    assert denied.allowed is False
    assert denied.count == 2
    assert denied.remaining == 0


def test_denied_requests_are_not_counted() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    ledger.record("k", 0)
    for t in (1, 2, 3):
        assert ledger.record("k", t).allowed is False
    assert ledger.remaining("k", 4) == 0
    assert ledger.status("k", 4).count == 1


def test_window_rollover_resets_count_at_boundary() -> None:
    ledger = QuotaWindowLedger(limit=2, window_seconds=10)
    ledger.record("k", 0)
    ledger.record("k", 9)
    assert ledger.record("k", 9.5).allowed is False
    rolled = ledger.record("k", 10)
    assert rolled.allowed is True
    assert rolled.window_index == 1
    assert rolled.window_start == 10
    assert rolled.window_end == 20
    assert rolled.count == 1
    assert rolled.remaining == 1


def test_window_boundaries_are_half_open() -> None:
    ledger = QuotaWindowLedger(limit=5, window_seconds=10)
    assert ledger.record("k", 19.999).window_index == 1
    assert ledger.record("k", 20).window_index == 2


def test_rollover_skips_empty_windows() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    ledger.record("k", 5)
    status = ledger.record("k", 1000)
    assert status.allowed is True
    assert status.window_index == 100
    assert status.window_start == 1000


def test_keys_are_counted_independently() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    assert ledger.record("a", 0).allowed is True
    assert ledger.record("b", 0).allowed is True
    assert ledger.record("a", 1).allowed is False
    assert ledger.remaining("b", 1) == 0


def test_cost_consumes_multiple_units() -> None:
    ledger = QuotaWindowLedger(limit=10, window_seconds=10)
    status = ledger.record("k", 0, cost=4)
    assert status.allowed is True
    assert status.count == 4
    assert status.remaining == 6


def test_cost_that_exceeds_remaining_is_denied_without_counting() -> None:
    ledger = QuotaWindowLedger(limit=10, window_seconds=10)
    ledger.record("k", 0, cost=7)
    denied = ledger.record("k", 1, cost=4)
    assert denied.allowed is False
    assert denied.count == 7
    assert denied.remaining == 3
    assert ledger.record("k", 2, cost=3).allowed is True


def test_cost_larger_than_limit_is_always_denied() -> None:
    ledger = QuotaWindowLedger(limit=5, window_seconds=10)
    status = ledger.record("k", 0, cost=6)
    assert status.allowed is False
    assert status.count == 0
    assert status.remaining == 5


def test_remaining_does_not_consume_quota() -> None:
    ledger = QuotaWindowLedger(limit=3, window_seconds=10)
    assert ledger.remaining("k", 0) == 3
    assert ledger.remaining("k", 0) == 3
    ledger.record("k", 0)
    assert ledger.remaining("k", 1) == 2


def test_remaining_reports_full_quota_after_rollover() -> None:
    ledger = QuotaWindowLedger(limit=3, window_seconds=10)
    ledger.record("k", 0)
    ledger.record("k", 0)
    assert ledger.remaining("k", 9) == 1
    assert ledger.remaining("k", 10) == 3


def test_status_does_not_consume_quota() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    snapshot = ledger.status("k", 0)
    assert snapshot.allowed is True
    assert snapshot.count == 0
    assert snapshot.remaining == 1
    assert ledger.record("k", 0).allowed is True
    full = ledger.status("k", 0)
    assert full.allowed is False
    assert full.remaining == 0


def test_status_reports_window_bounds() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=30)
    status = ledger.status("k", 45.5)
    assert status.window_index == 1
    assert status.window_start == 30
    assert status.reset_at == 60


def test_fresh_key_status_uses_full_limit() -> None:
    ledger = QuotaWindowLedger(limit=4, window_seconds=10)
    assert ledger.remaining("never-seen", 123) == 4


def test_reset_forgets_key_state() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    ledger.record("k", 0)
    assert ledger.record("k", 1).allowed is False
    ledger.reset("k")
    assert ledger.record("k", 2).allowed is True


def test_reset_unknown_key_is_noop() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    ledger.reset("missing")
    assert ledger.remaining("missing", 0) == 1


def test_zero_timestamp_is_valid() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    status = ledger.record("k", 0)
    assert status.window_index == 0
    assert status.window_start == 0


def test_same_sequence_yields_same_results() -> None:
    calls = [("a", 0), ("b", 1), ("a", 2), ("a", 11), ("a", 12), ("b", 25)]

    def run() -> list[QuotaStatus]:
        ledger = QuotaWindowLedger(limit=1, window_seconds=10)
        return [ledger.record(key, t) for key, t in calls]

    assert run() == run()


def test_quota_status_is_frozen() -> None:
    status = QuotaWindowLedger(limit=1, window_seconds=10).record("k", 0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        status.count = 99  # type: ignore[misc]


@pytest.mark.parametrize("bad", [0, -1, 1.5, "3", None])
def test_limit_must_be_positive_int(bad: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        QuotaWindowLedger(limit=bad, window_seconds=10)  # type: ignore[arg-type]


def test_limit_rejects_bool() -> None:
    with pytest.raises(TypeError):
        QuotaWindowLedger(limit=True, window_seconds=10)  # type: ignore[arg-type]


def test_limit_wrong_type_raises_type_error() -> None:
    with pytest.raises(TypeError, match="limit"):
        QuotaWindowLedger(limit="3", window_seconds=10)  # type: ignore[arg-type]


def test_limit_non_positive_raises_value_error() -> None:
    with pytest.raises(ValueError, match="limit"):
        QuotaWindowLedger(limit=0, window_seconds=10)


@pytest.mark.parametrize("bad", [0, -5, 2.0, "10", None])
def test_window_seconds_must_be_positive_int(bad: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        QuotaWindowLedger(limit=1, window_seconds=bad)  # type: ignore[arg-type]


def test_window_seconds_rejects_bool() -> None:
    with pytest.raises(TypeError, match="window_seconds"):
        QuotaWindowLedger(limit=1, window_seconds=True)  # type: ignore[arg-type]


def test_window_seconds_non_positive_raises_value_error() -> None:
    with pytest.raises(ValueError, match="window_seconds"):
        QuotaWindowLedger(limit=1, window_seconds=-1)


def test_key_must_be_str() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    with pytest.raises(TypeError, match="key"):
        ledger.record(42, 0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="key"):
        ledger.remaining(None, 0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="key"):
        ledger.status(b"k", 0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="key"):
        ledger.reset(1)  # type: ignore[arg-type]


def test_key_must_not_be_empty() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    with pytest.raises(ValueError, match="key"):
        ledger.record("", 0)
    with pytest.raises(ValueError, match="key"):
        ledger.remaining("", 0)


@pytest.mark.parametrize("bad", ["0", None, True, [1]])
def test_now_must_be_numeric(bad: object) -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    with pytest.raises(TypeError, match="now"):
        ledger.record("k", bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_now_must_be_finite(bad: float) -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    with pytest.raises(ValueError, match="finite"):
        ledger.record("k", bad)


def test_negative_now_is_rejected() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    with pytest.raises(ValueError, match="negative"):
        ledger.record("k", -1)
    with pytest.raises(ValueError, match="negative"):
        ledger.remaining("k", -0.5)
    with pytest.raises(ValueError, match="negative"):
        ledger.status("k", -10)


@pytest.mark.parametrize("bad", [0, -1, 1.0, True, "1"])
def test_cost_must_be_positive_int(bad: object) -> None:
    ledger = QuotaWindowLedger(limit=5, window_seconds=10)
    with pytest.raises((TypeError, ValueError)):
        ledger.record("k", 0, cost=bad)  # type: ignore[arg-type]


def test_cost_wrong_type_raises_type_error() -> None:
    ledger = QuotaWindowLedger(limit=5, window_seconds=10)
    with pytest.raises(TypeError, match="cost"):
        ledger.record("k", 0, cost=1.0)  # type: ignore[arg-type]


def test_cost_zero_raises_value_error() -> None:
    ledger = QuotaWindowLedger(limit=5, window_seconds=10)
    with pytest.raises(ValueError, match="cost"):
        ledger.record("k", 0, cost=0)


def test_backwards_timestamp_across_windows_is_rejected() -> None:
    ledger = QuotaWindowLedger(limit=5, window_seconds=10)
    ledger.record("k", 25)
    with pytest.raises(ValueError, match="backwards"):
        ledger.record("k", 5)
    with pytest.raises(ValueError, match="backwards"):
        ledger.remaining("k", 9)
    with pytest.raises(ValueError, match="backwards"):
        ledger.status("k", 0)


def test_backwards_check_is_per_key() -> None:
    ledger = QuotaWindowLedger(limit=5, window_seconds=10)
    ledger.record("late", 100)
    assert ledger.record("early", 5).allowed is True


def test_same_window_out_of_order_timestamps_are_allowed() -> None:
    ledger = QuotaWindowLedger(limit=5, window_seconds=10)
    ledger.record("k", 9)
    status = ledger.record("k", 1)
    assert status.allowed is True
    assert status.count == 2


def test_float_now_uses_floor_for_window_index() -> None:
    ledger = QuotaWindowLedger(limit=5, window_seconds=10)
    assert ledger.status("k", 0.0).window_index == 0
    assert ledger.status("k", 9.999999).window_index == 0
    assert ledger.status("k", 10.0).window_index == 1


def test_quota_status_is_deterministic_for_repeat_queries() -> None:
    ledger = QuotaWindowLedger(limit=2, window_seconds=10)
    ledger.record("k", 3)
    first = ledger.status("k", 4)
    second = ledger.status("k", 4)
    assert first == second
