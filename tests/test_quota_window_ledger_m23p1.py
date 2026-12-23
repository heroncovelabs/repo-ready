from __future__ import annotations

import pytest

from repo_ready.quota_window_ledger_m23p1 import (
    QuotaDecision,
    QuotaStatus,
    QuotaWindowError,
    QuotaWindowLedger,
)


def test_window_start_is_epoch_aligned() -> None:
    ledger = QuotaWindowLedger(limit=3, window_seconds=60)
    assert ledger.window_start(0) == 0
    assert ledger.window_start(59) == 0
    assert ledger.window_start(60) == 60
    assert ledger.window_start(125) == 120


def test_record_counts_and_reports_remaining() -> None:
    ledger = QuotaWindowLedger(limit=3, window_seconds=60)
    first = ledger.record("acme", 10)
    assert first == QuotaDecision(
        allowed=True,
        requested=1,
        status=QuotaStatus(tenant="acme", window_start=0, window_end=60, limit=3, used=1),
    )
    assert first.status.remaining == 2
    assert ledger.record("acme", 20, count=2).status.remaining == 0
    assert ledger.remaining("acme", 30) == 0


def test_request_over_limit_is_rejected_and_not_counted() -> None:
    ledger = QuotaWindowLedger(limit=3, window_seconds=60)
    ledger.record("acme", 0, count=2)
    rejected = ledger.record("acme", 1, count=2)
    assert rejected.allowed is False
    assert rejected.requested == 2
    assert rejected.status.used == 2
    assert rejected.status.remaining == 1
    assert ledger.record("acme", 2).allowed is True
    assert ledger.record("acme", 3).allowed is False
    assert ledger.status("acme", 3).used == 3


def test_count_larger_than_limit_is_rejected_on_fresh_window() -> None:
    ledger = QuotaWindowLedger(limit=2, window_seconds=10)
    decision = ledger.record("acme", 0, count=3)
    assert decision.allowed is False
    assert decision.status.used == 0
    assert ledger.remaining("acme", 0) == 2


def test_rollover_resets_count_at_window_boundary() -> None:
    ledger = QuotaWindowLedger(limit=2, window_seconds=60)
    ledger.record("acme", 58, count=2)
    assert ledger.record("acme", 59).allowed is False
    rolled = ledger.record("acme", 60)
    assert rolled.allowed is True
    assert rolled.status == QuotaStatus(
        tenant="acme", window_start=60, window_end=120, limit=2, used=1
    )


def test_rollover_after_skipping_several_windows() -> None:
    ledger = QuotaWindowLedger(limit=5, window_seconds=10)
    ledger.record("acme", 5, count=5)
    assert ledger.remaining("acme", 9) == 0
    assert ledger.remaining("acme", 1_000) == 5
    assert ledger.record("acme", 1_000).status.window_start == 1_000


def test_tenants_are_tracked_independently() -> None:
    ledger = QuotaWindowLedger(limit=2, window_seconds=60)
    ledger.record("acme", 0, count=2)
    assert ledger.record("acme", 1).allowed is False
    assert ledger.record("globex", 1).allowed is True
    assert ledger.remaining("globex", 1) == 1
    assert ledger.remaining("acme", 1) == 0


def test_tenant_keys_are_exact() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=60)
    ledger.record("acme", 0)
    assert ledger.remaining("Acme", 0) == 1
    assert ledger.remaining(" acme", 0) == 1


def test_status_for_unknown_tenant_is_full_quota_and_does_not_record() -> None:
    ledger = QuotaWindowLedger(limit=4, window_seconds=30)
    status = ledger.status("new", 45)
    assert status == QuotaStatus(tenant="new", window_start=30, window_end=60, limit=4, used=0)
    assert status.remaining == 4
    assert ledger.snapshot(45) == ()


def test_status_does_not_advance_clock() -> None:
    ledger = QuotaWindowLedger(limit=4, window_seconds=30)
    ledger.record("acme", 10)
    assert ledger.remaining("acme", 100) == 4
    assert ledger.record("acme", 20).status.used == 2


def test_snapshot_is_sorted_and_limited_to_current_window() -> None:
    ledger = QuotaWindowLedger(limit=5, window_seconds=60)
    ledger.record("stale", 0)
    ledger.record("zeta", 61, count=2)
    ledger.record("alpha", 62)
    ledger.record("mid", 63, count=5)
    snapshot = ledger.snapshot(70)
    assert [status.tenant for status in snapshot] == ["alpha", "mid", "zeta"]
    assert [status.remaining for status in snapshot] == [4, 0, 3]
    assert all(status.window_start == 60 for status in snapshot)
    assert ledger.snapshot(70) == snapshot
    assert ledger.snapshot(120) == ()


def test_identical_call_sequences_give_identical_results() -> None:
    def run() -> list[QuotaDecision]:
        ledger = QuotaWindowLedger(limit=2, window_seconds=5)
        calls = [("a", 0), ("b", 1), ("a", 2), ("a", 3), ("a", 5), ("b", 9)]
        return [ledger.record(tenant, now) for tenant, now in calls]

    first = run()
    assert first == run()
    assert [decision.allowed for decision in first] == [True, True, True, False, True, True]


def test_same_timestamp_is_allowed_repeatedly() -> None:
    ledger = QuotaWindowLedger(limit=3, window_seconds=1)
    for _ in range(3):
        assert ledger.record("acme", 7).allowed is True
    assert ledger.record("acme", 7).allowed is False


def test_backwards_time_is_rejected() -> None:
    ledger = QuotaWindowLedger(limit=3, window_seconds=60)
    ledger.record("acme", 100)
    with pytest.raises(QuotaWindowError, match="backwards"):
        ledger.record("acme", 99)
    with pytest.raises(QuotaWindowError, match="backwards"):
        ledger.record("other", 50)
    with pytest.raises(QuotaWindowError, match="backwards"):
        ledger.status("acme", 99)
    with pytest.raises(QuotaWindowError, match="backwards"):
        ledger.snapshot(0)
    assert ledger.status("acme", 100).used == 1


@pytest.mark.parametrize(
    ("limit", "window_seconds"),
    [(0, 60), (-1, 60), (1, 0), (1, -5), (True, 60), (1, False), (1.5, 60), (1, "60"), (None, 60)],
)
def test_invalid_configuration_is_rejected(limit: object, window_seconds: object) -> None:
    with pytest.raises(QuotaWindowError):
        QuotaWindowLedger(limit=limit, window_seconds=window_seconds)  # type: ignore[arg-type]


@pytest.mark.parametrize("tenant", ["", "   ", None, 42, b"acme"])
def test_invalid_tenant_is_rejected(tenant: object) -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=60)
    with pytest.raises(QuotaWindowError, match="tenant"):
        ledger.record(tenant, 0)  # type: ignore[arg-type]
    with pytest.raises(QuotaWindowError, match="tenant"):
        ledger.status(tenant, 0)  # type: ignore[arg-type]


@pytest.mark.parametrize("now", [-1, 1.0, True, "5", None])
def test_invalid_timestamp_is_rejected(now: object) -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=60)
    with pytest.raises(QuotaWindowError, match="now"):
        ledger.record("acme", now)  # type: ignore[arg-type]
    with pytest.raises(QuotaWindowError, match="now"):
        ledger.window_start(now)  # type: ignore[arg-type]
    with pytest.raises(QuotaWindowError, match="now"):
        ledger.snapshot(now)  # type: ignore[arg-type]


@pytest.mark.parametrize("count", [0, -2, 1.0, True, None])
def test_invalid_count_is_rejected_without_side_effects(count: object) -> None:
    ledger = QuotaWindowLedger(limit=2, window_seconds=60)
    with pytest.raises(QuotaWindowError, match="count"):
        ledger.record("acme", 10, count=count)  # type: ignore[arg-type]
    assert ledger.remaining("acme", 0) == 2


def test_error_is_value_error() -> None:
    assert issubclass(QuotaWindowError, ValueError)
