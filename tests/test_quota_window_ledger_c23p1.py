from __future__ import annotations

import pytest

from repo_ready.quota_window_ledger_c23p1 import QuotaStatus, QuotaWindowLedger


def test_constructor_exposes_settings() -> None:
    ledger = QuotaWindowLedger(limit=3, window_seconds=10)
    assert ledger.limit == 3
    assert ledger.window_seconds == 10


def test_window_start_aligns_to_multiples() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    assert ledger.window_start(0) == 0
    assert ledger.window_start(9) == 0
    assert ledger.window_start(10) == 10
    assert ledger.window_start(27) == 20


def test_consume_within_limit_is_allowed_and_counted() -> None:
    ledger = QuotaWindowLedger(limit=3, window_seconds=10)
    first = ledger.consume("tenant-a", 0)
    assert first == QuotaStatus(
        key="tenant-a",
        window_start=0,
        window_end=10,
        used=1,
        limit=3,
        remaining=2,
        allowed=True,
    )
    second = ledger.consume("tenant-a", 5)
    assert second.used == 2
    assert second.remaining == 1
    third = ledger.consume("tenant-a", 9)
    assert third.used == 3
    assert third.remaining == 0
    assert third.allowed is True


def test_consume_over_limit_is_rejected_and_not_counted() -> None:
    ledger = QuotaWindowLedger(limit=2, window_seconds=10)
    ledger.consume("t", 0)
    ledger.consume("t", 0)
    rejected = ledger.consume("t", 1)
    assert rejected.allowed is False
    assert rejected.used == 2
    assert rejected.remaining == 0
    assert ledger.status("t", 2).used == 2


def test_rejected_then_smaller_amount_still_fits() -> None:
    ledger = QuotaWindowLedger(limit=5, window_seconds=10)
    ledger.consume("t", 0, amount=4)
    too_big = ledger.consume("t", 0, amount=2)
    assert too_big.allowed is False
    assert too_big.used == 4
    fits = ledger.consume("t", 0, amount=1)
    assert fits.allowed is True
    assert fits.used == 5


def test_amount_larger_than_limit_is_always_rejected() -> None:
    ledger = QuotaWindowLedger(limit=3, window_seconds=10)
    result = ledger.consume("t", 0, amount=4)
    assert result.allowed is False
    assert result.used == 0
    assert result.remaining == 3


def test_window_rolls_over_deterministically() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    assert ledger.consume("t", 0).allowed is True
    assert ledger.consume("t", 9).allowed is False
    rolled = ledger.consume("t", 10)
    assert rolled.allowed is True
    assert rolled.window_start == 10
    assert rolled.window_end == 20
    assert rolled.used == 1


def test_window_skipping_many_windows_resets_count() -> None:
    ledger = QuotaWindowLedger(limit=2, window_seconds=5)
    ledger.consume("t", 0)
    ledger.consume("t", 1)
    later = ledger.status("t", 1000)
    assert later.used == 0
    assert later.remaining == 2
    assert later.window_start == 1000
    assert later.window_end == 1005


def test_status_does_not_consume() -> None:
    ledger = QuotaWindowLedger(limit=2, window_seconds=10)
    before = ledger.status("t", 0)
    assert before.used == 0
    assert before.remaining == 2
    assert before.allowed is True
    ledger.status("t", 0)
    assert ledger.consume("t", 0).used == 1


def test_status_reports_exhausted_quota_as_not_allowed() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    ledger.consume("t", 0)
    report = ledger.status("t", 3)
    assert report.allowed is False
    assert report.remaining == 0


def test_status_for_unknown_key_is_empty() -> None:
    ledger = QuotaWindowLedger(limit=4, window_seconds=10)
    report = ledger.status("new", 12)
    assert report.used == 0
    assert report.remaining == 4
    assert report.window_start == 10


def test_tenants_are_isolated() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    assert ledger.consume("a", 0).allowed is True
    assert ledger.consume("a", 0).allowed is False
    assert ledger.consume("b", 0).allowed is True
    assert ledger.status("b", 0).used == 1


def test_reset_clears_only_that_key() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    ledger.consume("a", 0)
    ledger.consume("b", 0)
    ledger.reset("a")
    assert ledger.status("a", 0).used == 0
    assert ledger.status("b", 0).used == 1


def test_reset_unknown_key_is_noop() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    ledger.reset("missing")
    assert ledger.status("missing", 0).used == 0


def test_zero_amount_is_rejected() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    with pytest.raises(ValueError):
        ledger.consume("t", 0, amount=0)


def test_negative_amount_is_rejected() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    with pytest.raises(ValueError):
        ledger.consume("t", 0, amount=-1)


def test_amount_must_be_int() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    with pytest.raises(TypeError):
        ledger.consume("t", 0, amount=1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ledger.consume("t", 0, amount=True)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_key", ["", None, 3, b"t"])
def test_invalid_key_is_rejected(bad_key: object) -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    with pytest.raises((TypeError, ValueError)):
        ledger.consume(bad_key, 0)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        ledger.status(bad_key, 0)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        ledger.reset(bad_key)  # type: ignore[arg-type]


def test_empty_key_raises_value_error() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    with pytest.raises(ValueError):
        ledger.consume("", 0)


def test_non_str_key_raises_type_error() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    with pytest.raises(TypeError):
        ledger.consume(None, 0)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_now", [-1, -100])
def test_negative_now_is_rejected(bad_now: int) -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    with pytest.raises(ValueError):
        ledger.consume("t", bad_now)
    with pytest.raises(ValueError):
        ledger.status("t", bad_now)
    with pytest.raises(ValueError):
        ledger.window_start(bad_now)


@pytest.mark.parametrize("bad_now", [1.5, "3", None, True])
def test_non_int_now_is_rejected(bad_now: object) -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    with pytest.raises(TypeError):
        ledger.consume("t", bad_now)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ledger.status("t", bad_now)  # type: ignore[arg-type]


def test_clock_going_backwards_is_rejected() -> None:
    ledger = QuotaWindowLedger(limit=5, window_seconds=10)
    ledger.consume("t", 50)
    with pytest.raises(ValueError):
        ledger.consume("t", 49)
    with pytest.raises(ValueError):
        ledger.status("other", 10)


def test_same_timestamp_is_allowed_repeatedly() -> None:
    ledger = QuotaWindowLedger(limit=2, window_seconds=10)
    ledger.consume("t", 7)
    ledger.status("t", 7)
    assert ledger.consume("t", 7).used == 2


def test_rejected_request_still_advances_clock() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    ledger.consume("t", 0)
    ledger.consume("t", 5)
    with pytest.raises(ValueError):
        ledger.consume("t", 4)


@pytest.mark.parametrize("bad_limit", [0, -1])
def test_limit_must_be_positive(bad_limit: int) -> None:
    with pytest.raises(ValueError):
        QuotaWindowLedger(limit=bad_limit, window_seconds=10)


@pytest.mark.parametrize("bad_window", [0, -5])
def test_window_seconds_must_be_positive(bad_window: int) -> None:
    with pytest.raises(ValueError):
        QuotaWindowLedger(limit=1, window_seconds=bad_window)


def test_constructor_rejects_non_int_settings() -> None:
    with pytest.raises(TypeError):
        QuotaWindowLedger(limit=1.0, window_seconds=10)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        QuotaWindowLedger(limit=1, window_seconds="10")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        QuotaWindowLedger(limit=False, window_seconds=10)  # type: ignore[arg-type]


def test_window_size_one_rolls_every_tick() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=1)
    assert ledger.consume("t", 0).allowed is True
    assert ledger.consume("t", 0).allowed is False
    assert ledger.consume("t", 1).allowed is True


def test_status_is_frozen_dataclass() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)
    report = ledger.status("t", 0)
    with pytest.raises(AttributeError):
        report.used = 5  # type: ignore[misc]
