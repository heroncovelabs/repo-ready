import dataclasses

import pytest

from repo_ready.d28f_retry_budget_167 import (
    CIRCUIT_CLOSED,
    CIRCUIT_OPEN,
    AttemptEvent,
    BudgetStatus,
    RetryBudgetPolicy,
    RetryBudgetTracker,
)


def make_tracker(**overrides) -> RetryBudgetTracker:
    kwargs = {"service": "payments", "budget_ratio": 0.5, "window_seconds": 10.0, "min_attempts": 1}
    kwargs.update(overrides)
    tracker = RetryBudgetTracker()
    tracker.register(RetryBudgetPolicy(**kwargs))
    return tracker


# --- RetryBudgetPolicy ---------------------------------------------------------


def test_policy_defaults_and_normalisation():
    policy = RetryBudgetPolicy(service="  api ", budget_ratio=1, window_seconds=5)
    assert policy.service == "api"
    assert policy.budget_ratio == 1.0
    assert policy.window_seconds == 5.0
    assert policy.min_attempts == 1


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"service": 3}, TypeError),
        ({"service": "  "}, ValueError),
        ({"budget_ratio": "0.1"}, TypeError),
        ({"budget_ratio": True}, TypeError),
        ({"budget_ratio": float("nan")}, ValueError),
        ({"budget_ratio": -0.01}, ValueError),
        ({"budget_ratio": 1.01}, ValueError),
        ({"window_seconds": 0}, ValueError),
        ({"window_seconds": -1}, ValueError),
        ({"window_seconds": float("inf")}, ValueError),
        ({"min_attempts": 0}, ValueError),
        ({"min_attempts": 1.5}, TypeError),
        ({"min_attempts": False}, TypeError),
    ],
)
def test_policy_rejects_invalid_values(kwargs, error):
    base = {"service": "api", "budget_ratio": 0.5, "window_seconds": 1.0, "min_attempts": 1}
    base.update(kwargs)
    with pytest.raises(error):
        RetryBudgetPolicy(**base)


def test_policy_boundary_ratios_are_accepted():
    assert RetryBudgetPolicy("a", 0, 1).budget_ratio == 0.0
    assert RetryBudgetPolicy("a", 1, 1).budget_ratio == 1.0


def test_attempt_event_validation():
    assert AttemptEvent(timestamp=0, is_retry=False).timestamp == 0.0
    with pytest.raises(ValueError):
        AttemptEvent(timestamp=-0.1, is_retry=False)
    with pytest.raises(TypeError):
        AttemptEvent(timestamp="1", is_retry=False)
    with pytest.raises(TypeError):
        AttemptEvent(timestamp=1.0, is_retry=1)


# --- tracker registration and recording ----------------------------------------


def test_register_and_list_services_sorted():
    tracker = RetryBudgetTracker()
    tracker.register(RetryBudgetPolicy("zeta", 0.5, 10))
    tracker.register(RetryBudgetPolicy("alpha", 0.5, 10))
    assert tracker.services() == ("alpha", "zeta")


def test_register_duplicate_and_wrong_type():
    tracker = make_tracker()
    with pytest.raises(ValueError):
        tracker.register(RetryBudgetPolicy("payments", 0.1, 1))
    with pytest.raises(TypeError):
        tracker.register("payments")  # type: ignore[arg-type]


def test_unknown_service_raises_key_error():
    tracker = make_tracker()
    with pytest.raises(KeyError):
        tracker.record("missing", 1.0, is_retry=False)
    with pytest.raises(KeyError):
        tracker.status("missing", 1.0)


def test_blank_service_name_raises_value_error():
    tracker = make_tracker()
    with pytest.raises(ValueError):
        tracker.status("  ", 1.0)
    with pytest.raises(TypeError):
        tracker.status(None, 1.0)  # type: ignore[arg-type]


def test_out_of_order_timestamps_rejected():
    tracker = make_tracker()
    tracker.record("payments", 5.0, is_retry=False)
    tracker.record("payments", 5.0, is_retry=True)  # equal timestamps allowed
    with pytest.raises(ValueError):
        tracker.record("payments", 4.9, is_retry=False)


def test_refused_out_of_order_record_leaves_state_unchanged():
    tracker = make_tracker(budget_ratio=0.5, min_attempts=1)
    tracker.record("payments", 5.0, is_retry=False)
    with pytest.raises(ValueError):
        tracker.record("payments", 4.0, is_retry=True)
    status = tracker.status("payments", 5.0)
    assert (status.attempts, status.retries) == (1, 0)
    assert status.circuit == CIRCUIT_CLOSED


def test_non_bool_retry_flag_is_refused_without_recording():
    tracker = make_tracker()
    with pytest.raises(TypeError):
        tracker.record("payments", 1.0, is_retry="yes")  # type: ignore[arg-type]
    assert tracker.status("payments", 1.0).attempts == 0


def test_record_many_validates_items():
    tracker = make_tracker()
    tracker.record_many("payments", [{"timestamp": 1, "is_retry": False}, {"timestamp": 2, "is_retry": True}])
    assert tracker.status("payments", 2).attempts == 2
    with pytest.raises(TypeError):
        tracker.record_many("payments", [("1", False)])
    with pytest.raises(ValueError):
        tracker.record_many("payments", [{"timestamp": 3}])


# --- status computation ---------------------------------------------------------


def test_empty_window_reports_closed_with_full_budget():
    tracker = make_tracker()
    status = tracker.status("payments", 100.0)
    assert status == BudgetStatus(
        service="payments",
        now=100.0,
        attempts=0,
        retries=0,
        retry_ratio=0.0,
        budget_ratio=0.5,
        budget_remaining=0.5,
        circuit=CIRCUIT_CLOSED,
    )
    assert not status.circuit_open


def test_ratio_and_remaining_budget():
    tracker = make_tracker(budget_ratio=0.5, min_attempts=1)
    for ts, retry in [(1, False), (2, True), (3, False), (4, False)]:
        tracker.record("payments", ts, is_retry=retry)
    status = tracker.status("payments", 5)
    assert (status.attempts, status.retries) == (4, 1)
    assert status.retry_ratio == pytest.approx(0.25)
    assert status.budget_remaining == pytest.approx(0.25)
    assert status.circuit == CIRCUIT_CLOSED


def test_circuit_opens_when_ratio_exceeds_budget():
    tracker = make_tracker(budget_ratio=0.5, min_attempts=2)
    tracker.record("payments", 1, is_retry=False)
    tracker.record("payments", 2, is_retry=True)
    tracker.record("payments", 3, is_retry=True)
    status = tracker.status("payments", 3)
    assert status.retry_ratio == pytest.approx(2 / 3)
    assert status.budget_remaining == 0.0
    assert status.circuit == CIRCUIT_OPEN
    assert status.circuit_open


def test_ratio_equal_to_budget_stays_closed():
    tracker = make_tracker(budget_ratio=0.5, min_attempts=2)
    tracker.record("payments", 1, is_retry=True)
    tracker.record("payments", 2, is_retry=False)
    status = tracker.status("payments", 2)
    assert status.retry_ratio == 0.5
    assert status.circuit == CIRCUIT_CLOSED


def test_min_attempts_gate_prevents_premature_open():
    tracker = make_tracker(budget_ratio=0.1, min_attempts=3)
    tracker.record("payments", 1, is_retry=True)
    tracker.record("payments", 2, is_retry=True)
    assert tracker.status("payments", 2).circuit == CIRCUIT_CLOSED
    tracker.record("payments", 3, is_retry=True)
    assert tracker.status("payments", 3).circuit == CIRCUIT_OPEN


def test_circuit_closes_when_old_retries_leave_window():
    tracker = make_tracker(budget_ratio=0.5, window_seconds=10, min_attempts=2)
    tracker.record("payments", 0, is_retry=True)
    tracker.record("payments", 1, is_retry=True)
    assert tracker.status("payments", 1).circuit == CIRCUIT_OPEN
    tracker.record("payments", 11, is_retry=False)
    tracker.record("payments", 12, is_retry=False)
    # window (2, 12]: only the two non-retries remain
    status = tracker.status("payments", 12)
    assert (status.attempts, status.retries) == (2, 0)
    assert status.circuit == CIRCUIT_CLOSED


def test_window_boundaries_are_half_open():
    tracker = make_tracker(budget_ratio=0.0, window_seconds=10, min_attempts=1)
    tracker.record("payments", 5, is_retry=True)
    # window is (now - 10, now]: at now = 15 the cutoff is 5, so the event at 5 is excluded
    assert tracker.status("payments", 15).attempts == 0
    # at now = 14.9 the cutoff is 4.9, so the event at 5 is still inside
    assert tracker.status("payments", 14.9).attempts == 1


def test_zero_budget_opens_on_any_retry():
    tracker = make_tracker(budget_ratio=0.0, min_attempts=1)
    tracker.record("payments", 1, is_retry=False)
    assert tracker.status("payments", 1).circuit == CIRCUIT_CLOSED
    tracker.record("payments", 2, is_retry=True)
    assert tracker.status("payments", 2).circuit == CIRCUIT_OPEN


def test_full_budget_never_opens():
    tracker = make_tracker(budget_ratio=1.0, min_attempts=1)
    for ts in range(5):
        tracker.record("payments", ts, is_retry=True)
    status = tracker.status("payments", 4)
    assert status.retry_ratio == 1.0
    assert status.circuit == CIRCUIT_CLOSED
    assert status.budget_remaining == 0.0


def test_status_rejects_invalid_now():
    tracker = make_tracker()
    with pytest.raises(ValueError):
        tracker.status("payments", -1)
    with pytest.raises(TypeError):
        tracker.status("payments", "1")  # type: ignore[arg-type]


def test_status_is_frozen():
    status = make_tracker().status("payments", 0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        status.circuit = CIRCUIT_OPEN  # type: ignore[misc]


def test_snapshot_is_sorted_and_deterministic():
    tracker = RetryBudgetTracker()
    tracker.register(RetryBudgetPolicy("b", 0.5, 10))
    tracker.register(RetryBudgetPolicy("a", 0.5, 10, min_attempts=1))
    tracker.record("b", 1, is_retry=True)
    snap = tracker.snapshot(1)
    assert [s.service for s in snap] == ["a", "b"]
    assert snap[0].circuit == CIRCUIT_CLOSED
    assert snap[1].circuit == CIRCUIT_OPEN
    assert tracker.snapshot(1) == snap
