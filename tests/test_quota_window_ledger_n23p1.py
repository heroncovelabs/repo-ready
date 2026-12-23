import pytest

from repo_ready.quota_window_ledger_n23p1 import (
    QuotaDecision,
    QuotaLedgerError,
    QuotaStatus,
    QuotaWindowLedger,
)


def test_records_until_limit_then_rejects() -> None:
    ledger = QuotaWindowLedger(limit=3, window_seconds=60)

    decisions = [ledger.record("acme", 10) for _ in range(4)]

    assert [d.allowed for d in decisions] == [True, True, True, False]
    assert [d.status.remaining for d in decisions] == [2, 1, 0, 0]
    assert decisions[-1].status.used == 3


def test_record_returns_full_decision() -> None:
    ledger = QuotaWindowLedger(limit=5, window_seconds=60)

    decision = ledger.record("acme", 75, cost=2)

    assert decision == QuotaDecision(
        allowed=True,
        cost=2,
        status=QuotaStatus("acme", 60, 120, used=2, limit=5),
    )
    assert decision.status.remaining == 3


def test_rejected_request_is_not_counted() -> None:
    ledger = QuotaWindowLedger(limit=5, window_seconds=60)
    ledger.record("acme", 0, cost=4)

    rejected = ledger.record("acme", 1, cost=2)
    accepted = ledger.record("acme", 2, cost=1)

    assert not rejected.allowed
    assert rejected.status.used == 4
    assert accepted.allowed
    assert accepted.status.remaining == 0


def test_cost_equal_to_limit_is_allowed_and_larger_is_rejected() -> None:
    ledger = QuotaWindowLedger(limit=5, window_seconds=60)

    assert not ledger.record("big", 0, cost=6).allowed
    assert ledger.record("exact", 0, cost=5).allowed
    assert ledger.status("exact", 0).remaining == 0


def test_tenants_are_tracked_independently() -> None:
    ledger = QuotaWindowLedger(limit=2, window_seconds=60)
    ledger.record("acme", 0)
    ledger.record("acme", 0)

    assert not ledger.record("acme", 1).allowed
    assert ledger.record("globex", 1).allowed
    assert ledger.status("globex", 1).remaining == 1


def test_rollover_resets_count_at_window_boundary() -> None:
    ledger = QuotaWindowLedger(limit=2, window_seconds=60)
    ledger.record("acme", 0)
    ledger.record("acme", 59)
    assert not ledger.record("acme", 59.999).allowed

    decision = ledger.record("acme", 60)

    assert decision.allowed
    assert decision.status == QuotaStatus("acme", 60, 120, used=1, limit=2)


def test_rollover_across_several_empty_windows() -> None:
    ledger = QuotaWindowLedger(limit=2, window_seconds=10)
    ledger.record("acme", 5, cost=2)

    status = ledger.status("acme", 47)

    assert status == QuotaStatus("acme", 40, 50, used=0, limit=2)


def test_status_does_not_mutate_ledger() -> None:
    ledger = QuotaWindowLedger(limit=3, window_seconds=60)
    ledger.record("acme", 0)

    assert ledger.status("acme", 120).used == 0
    # Querying a later window does not roll the stored counter forward.
    assert ledger.status("acme", 30).used == 1
    assert ledger.status("unknown", 30) == QuotaStatus("unknown", 0, 60, 0, 3)
    assert ledger.snapshot(30) == (QuotaStatus("acme", 0, 60, 1, 3),)


def test_snapshot_is_sorted_by_tenant_and_reflects_rollover() -> None:
    ledger = QuotaWindowLedger(limit=4, window_seconds=60)
    ledger.record("zeta", 0, cost=3)
    ledger.record("alpha", 61, cost=1)
    ledger.record("mid", 70, cost=2)

    snapshot = ledger.snapshot(90)

    assert snapshot == (
        QuotaStatus("alpha", 60, 120, 1, 4),
        QuotaStatus("mid", 60, 120, 2, 4),
        QuotaStatus("zeta", 60, 120, 0, 4),
    )
    assert [s.remaining for s in snapshot] == [3, 2, 4]


def test_snapshot_of_empty_ledger_is_empty() -> None:
    assert QuotaWindowLedger(limit=1, window_seconds=1).snapshot(0) == ()


def test_origin_shifts_window_alignment() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=60, origin=15)

    assert ledger.window_start(15) == 15
    assert ledger.window_start(74) == 15
    assert ledger.window_start(75) == 75
    assert ledger.window_start(14) == -45


def test_window_start_handles_negative_and_float_timestamps() -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=10)

    assert ledger.window_start(0) == 0
    assert ledger.window_start(9.5) == 0
    assert ledger.window_start(-0.5) == -10
    assert ledger.window_start(-10) == -10
    assert ledger.window_start(10**12 + 3) == 10**12


def test_timestamps_within_current_window_may_arrive_out_of_order() -> None:
    ledger = QuotaWindowLedger(limit=3, window_seconds=60)
    ledger.record("acme", 50)

    assert ledger.record("acme", 5).status.used == 2


def test_timestamp_in_earlier_window_is_rejected() -> None:
    ledger = QuotaWindowLedger(limit=3, window_seconds=60)
    ledger.record("acme", 125)

    with pytest.raises(QuotaLedgerError, match="before its current window 120"):
        ledger.record("acme", 119)
    with pytest.raises(QuotaLedgerError, match="before its current window"):
        ledger.status("acme", 0)
    with pytest.raises(QuotaLedgerError, match="before its current window"):
        ledger.snapshot(0)
    # Other tenants are unaffected.
    assert ledger.record("globex", 0).allowed


def test_identical_call_sequences_are_deterministic() -> None:
    def run() -> list[QuotaDecision]:
        ledger = QuotaWindowLedger(limit=3, window_seconds=30)
        events = [("b", 0, 2), ("a", 1, 1), ("b", 2, 2), ("a", 31, 3), ("b", 45, 1)]
        return [ledger.record(t, ts, cost) for t, ts, cost in events]

    assert run() == run()


def test_properties_expose_configuration() -> None:
    ledger = QuotaWindowLedger(limit=7, window_seconds=30)

    assert ledger.limit == 7
    assert ledger.window_seconds == 30


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"limit": 0, "window_seconds": 60}, "limit must be positive"),
        ({"limit": -1, "window_seconds": 60}, "limit must be positive"),
        ({"limit": 1.5, "window_seconds": 60}, "limit must be an int"),
        ({"limit": True, "window_seconds": 60}, "limit must be an int"),
        ({"limit": 1, "window_seconds": 0}, "window_seconds must be positive"),
        ({"limit": 1, "window_seconds": "60"}, "window_seconds must be an int"),
        ({"limit": 1, "window_seconds": 60, "origin": float("nan")}, "origin must be finite"),
        ({"limit": 1, "window_seconds": 60, "origin": None}, "origin must be a number"),
    ],
)
def test_invalid_configuration_raises(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(QuotaLedgerError, match=message):
        QuotaWindowLedger(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("tenant", ["", "   ", None, 42])
def test_invalid_tenant_raises(tenant: object) -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=60)

    with pytest.raises(QuotaLedgerError, match="tenant must be a non-empty string"):
        ledger.record(tenant, 0)  # type: ignore[arg-type]
    with pytest.raises(QuotaLedgerError, match="tenant must be a non-empty string"):
        ledger.status(tenant, 0)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("cost", "message"),
    [
        (0, "cost must be positive"),
        (-2, "cost must be positive"),
        (1.0, "cost must be an int"),
        (False, "cost must be an int"),
    ],
)
def test_invalid_cost_raises(cost: object, message: str) -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=60)

    with pytest.raises(QuotaLedgerError, match=message):
        ledger.record("acme", 0, cost=cost)  # type: ignore[arg-type]
    assert ledger.snapshot(0) == ()


@pytest.mark.parametrize(
    ("timestamp", "message"),
    [
        (float("inf"), "timestamp must be finite"),
        (float("-inf"), "timestamp must be finite"),
        (float("nan"), "timestamp must be finite"),
        ("10", "timestamp must be a number"),
        (None, "timestamp must be a number"),
        (True, "timestamp must be a number"),
    ],
)
def test_invalid_timestamp_raises(timestamp: object, message: str) -> None:
    ledger = QuotaWindowLedger(limit=1, window_seconds=60)

    with pytest.raises(QuotaLedgerError, match=message):
        ledger.record("acme", timestamp)  # type: ignore[arg-type]
    with pytest.raises(QuotaLedgerError, match=message):
        ledger.status("acme", timestamp)  # type: ignore[arg-type]
    with pytest.raises(QuotaLedgerError, match=message):
        ledger.snapshot(timestamp)  # type: ignore[arg-type]
    with pytest.raises(QuotaLedgerError, match=message):
        ledger.window_start(timestamp)  # type: ignore[arg-type]


def test_error_type_is_value_error() -> None:
    assert issubclass(QuotaLedgerError, ValueError)
