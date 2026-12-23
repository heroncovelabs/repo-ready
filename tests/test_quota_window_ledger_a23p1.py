import math

import pytest

from repo_ready.quota_window_ledger_a23p1 import (
    QuotaDecision,
    QuotaLedgerError,
    QuotaStatus,
    QuotaWindowLedger,
)


def make_ledger(limit: int = 3, window_seconds: int = 60, origin: float = 0) -> QuotaWindowLedger:
    return QuotaWindowLedger(limit=limit, window_seconds=window_seconds, origin=origin)


# --- construction -----------------------------------------------------------


def test_constructor_exposes_configuration() -> None:
    ledger = make_ledger(limit=5, window_seconds=10, origin=100)
    assert (ledger.limit, ledger.window_seconds, ledger.origin) == (5, 10, 100)


@pytest.mark.parametrize("limit", [0, -1, 1.5, True, "3", None])
def test_constructor_rejects_invalid_limit(limit: object) -> None:
    with pytest.raises(QuotaLedgerError, match="limit"):
        QuotaWindowLedger(limit=limit, window_seconds=60)  # type: ignore[arg-type]


@pytest.mark.parametrize("window_seconds", [0, -60, 60.0, False, "60"])
def test_constructor_rejects_invalid_window(window_seconds: object) -> None:
    with pytest.raises(QuotaLedgerError, match="window_seconds"):
        QuotaWindowLedger(limit=1, window_seconds=window_seconds)  # type: ignore[arg-type]


@pytest.mark.parametrize("origin", [math.nan, math.inf, -math.inf, True, "0", None])
def test_constructor_rejects_invalid_origin(origin: object) -> None:
    with pytest.raises(QuotaLedgerError, match="origin"):
        QuotaWindowLedger(limit=1, window_seconds=60, origin=origin)  # type: ignore[arg-type]


# --- window arithmetic -------------------------------------------------------


@pytest.mark.parametrize(
    ("timestamp", "index", "bounds"),
    [
        (0, 0, (0, 60)),
        (59, 0, (0, 60)),
        (59.999, 0, (0, 60)),
        (60, 1, (60, 120)),
        (125.5, 2, (120, 180)),
    ],
)
def test_window_index_and_bounds(timestamp: float, index: int, bounds: tuple[int, int]) -> None:
    ledger = make_ledger()
    assert ledger.window_index(timestamp) == index
    assert ledger.window_bounds(timestamp) == bounds


def test_window_alignment_respects_origin() -> None:
    ledger = make_ledger(window_seconds=10, origin=5)
    assert ledger.window_index(5) == 0
    assert ledger.window_index(14) == 0
    assert ledger.window_index(15) == 1
    assert ledger.window_bounds(27) == (25, 35)


def test_window_index_rejects_timestamp_before_origin() -> None:
    ledger = make_ledger(origin=100)
    with pytest.raises(QuotaLedgerError, match="before ledger origin"):
        ledger.window_index(99)


@pytest.mark.parametrize("timestamp", [math.nan, math.inf, True, "10", None])
def test_window_index_rejects_invalid_timestamp(timestamp: object) -> None:
    with pytest.raises(QuotaLedgerError, match="timestamp"):
        make_ledger().window_index(timestamp)  # type: ignore[arg-type]


# --- consume ----------------------------------------------------------------


def test_consume_admits_until_limit_then_denies() -> None:
    ledger = make_ledger(limit=3)
    decisions = [ledger.consume("tenant-a", t) for t in (0, 10, 20, 30)]
    assert [d.allowed for d in decisions] == [True, True, True, False]
    assert [d.status.remaining for d in decisions] == [2, 1, 0, 0]
    assert decisions[-1].status.used == 3
    assert decisions[-1].status.exhausted


def test_consume_returns_full_decision() -> None:
    ledger = make_ledger(limit=5)
    decision = ledger.consume("tenant-a", 61, cost=2)
    assert decision == QuotaDecision(
        allowed=True,
        cost=2,
        status=QuotaStatus(key="tenant-a", window_start=60, window_end=120, used=2, limit=5),
    )


def test_denied_request_is_not_counted() -> None:
    ledger = make_ledger(limit=5)
    assert ledger.consume("tenant-a", 0, cost=4).allowed
    denied = ledger.consume("tenant-a", 1, cost=2)
    assert not denied.allowed
    assert denied.status.used == 4
    assert ledger.consume("tenant-a", 2, cost=1).allowed
    assert ledger.remaining("tenant-a", 2) == 0


def test_cost_equal_to_limit_is_allowed_and_larger_is_denied() -> None:
    ledger = make_ledger(limit=3)
    assert ledger.consume("a", 0, cost=3).allowed
    assert not ledger.consume("b", 0, cost=4).allowed
    assert ledger.remaining("b", 0) == 3


def test_tenants_are_tracked_independently() -> None:
    ledger = make_ledger(limit=2)
    ledger.consume("a", 0)
    ledger.consume("a", 1)
    assert not ledger.consume("a", 2).allowed
    assert ledger.consume("b", 2).allowed
    assert ledger.remaining("a", 3) == 0
    assert ledger.remaining("b", 3) == 1


def test_rollover_resets_count_at_window_boundary() -> None:
    ledger = make_ledger(limit=2)
    ledger.consume("a", 58)
    ledger.consume("a", 59)
    assert not ledger.consume("a", 59.9).allowed
    decision = ledger.consume("a", 60)
    assert decision.allowed
    assert decision.status.used == 1
    assert (decision.status.window_start, decision.status.window_end) == (60, 120)


def test_rollover_skipping_multiple_windows() -> None:
    ledger = make_ledger(limit=2)
    ledger.consume("a", 0, cost=2)
    decision = ledger.consume("a", 600)
    assert decision.allowed
    assert decision.status.used == 1
    assert decision.status.window_start == 600


def test_consume_rejects_timestamp_before_current_window() -> None:
    ledger = make_ledger()
    ledger.consume("a", 120)
    with pytest.raises(QuotaLedgerError, match="before its current window starting at 120"):
        ledger.consume("a", 119)
    # Other tenants are unaffected by tenant "a"'s window.
    assert ledger.consume("b", 0).allowed


def test_out_of_order_timestamps_within_window_are_accepted() -> None:
    ledger = make_ledger(limit=3)
    ledger.consume("a", 50)
    assert ledger.consume("a", 10).allowed
    assert ledger.remaining("a", 0) == 1


@pytest.mark.parametrize("cost", [0, -1, 1.0, True, "1", None])
def test_consume_rejects_invalid_cost(cost: object) -> None:
    ledger = make_ledger()
    with pytest.raises(QuotaLedgerError, match="cost"):
        ledger.consume("a", 0, cost=cost)  # type: ignore[arg-type]
    assert ledger.snapshot(0) == ()


@pytest.mark.parametrize("key", ["", "   ", None, 5, b"a"])
def test_consume_rejects_invalid_key(key: object) -> None:
    with pytest.raises(QuotaLedgerError, match="key"):
        make_ledger().consume(key, 0)  # type: ignore[arg-type]


def test_consume_rejects_timestamp_before_origin() -> None:
    ledger = make_ledger(origin=1000)
    with pytest.raises(QuotaLedgerError, match="before ledger origin"):
        ledger.consume("a", 999)


# --- status / remaining ------------------------------------------------------


def test_status_for_unknown_key_reports_full_quota() -> None:
    status = make_ledger(limit=4).status("ghost", 75)
    assert status == QuotaStatus(key="ghost", window_start=60, window_end=120, used=0, limit=4)
    assert status.remaining == 4
    assert not status.exhausted


def test_status_does_not_mutate_ledger() -> None:
    ledger = make_ledger(limit=2)
    ledger.consume("a", 0)
    assert ledger.status("a", 500).used == 0
    # Peeking at a future window must not roll the stored window forward.
    assert ledger.status("a", 1).used == 1
    assert ledger.snapshot(0) == (
        QuotaStatus(key="a", window_start=0, window_end=60, used=1, limit=2),
    )


def test_status_rejects_timestamp_before_current_window() -> None:
    ledger = make_ledger()
    ledger.consume("a", 300)
    with pytest.raises(QuotaLedgerError, match="before its current window"):
        ledger.status("a", 0)
    with pytest.raises(QuotaLedgerError, match="before its current window"):
        ledger.remaining("a", 0)


def test_remaining_rejects_invalid_key() -> None:
    with pytest.raises(QuotaLedgerError, match="key"):
        make_ledger().remaining("", 0)


# --- snapshot ----------------------------------------------------------------


def test_snapshot_is_sorted_and_limited_to_window() -> None:
    ledger = make_ledger(limit=5)
    ledger.consume("zeta", 0, cost=2)
    ledger.consume("alpha", 10)
    ledger.consume("mid", 5)
    ledger.consume("late", 70)
    snapshot = ledger.snapshot(30)
    assert [s.key for s in snapshot] == ["alpha", "mid", "zeta"]
    assert [s.remaining for s in snapshot] == [4, 4, 3]
    assert ledger.snapshot(90) == (
        QuotaStatus(key="late", window_start=60, window_end=120, used=1, limit=5),
    )


def test_snapshot_empty_ledger_and_after_rollover() -> None:
    ledger = make_ledger()
    assert ledger.snapshot(0) == ()
    ledger.consume("a", 0)
    ledger.consume("a", 60)
    assert ledger.snapshot(0) == ()
    assert [s.key for s in ledger.snapshot(60)] == ["a"]


def test_snapshot_rejects_invalid_timestamp() -> None:
    with pytest.raises(QuotaLedgerError, match="timestamp"):
        make_ledger().snapshot(math.nan)


# --- determinism -------------------------------------------------------------


def test_identical_call_sequences_produce_identical_results() -> None:
    events = [("b", 0, 1), ("a", 5, 2), ("b", 30, 2), ("a", 61, 1), ("b", 62, 3), ("a", 119, 2)]

    def run() -> tuple[list[QuotaDecision], tuple[QuotaStatus, ...]]:
        ledger = make_ledger(limit=3)
        decisions = [ledger.consume(key, ts, cost) for key, ts, cost in events]
        return decisions, ledger.snapshot(100)

    first, second = run(), run()
    assert first == second
    assert [d.allowed for d in first[0]] == [True, True, True, True, True, True]
    assert [(s.key, s.used) for s in first[1]] == [("a", 3), ("b", 3)]
