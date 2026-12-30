from __future__ import annotations

import pytest

from repo_ready.d30a_retry_budget_057 import (
    CircuitState,
    CircuitTransition,
    RetryBudgetPolicy,
    RetryBudgetTracker,
    RetryObservation,
    WindowSnapshot,
    replay,
)


def _policy(**overrides) -> RetryBudgetPolicy:
    values = {"window_seconds": 10.0, "max_retry_ratio": 0.5, "min_requests": 2}
    values.update(overrides)
    return RetryBudgetPolicy(**values)


# --- policy validation ---------------------------------------------------


def test_policy_defaults() -> None:
    policy = RetryBudgetPolicy()
    assert policy.window_seconds == 60.0
    assert policy.max_retry_ratio == 0.2
    assert policy.min_requests == 10


@pytest.mark.parametrize("window", [0, -1, float("nan"), float("inf")])
def test_policy_rejects_bad_window(window) -> None:
    with pytest.raises(ValueError):
        RetryBudgetPolicy(window_seconds=window)


@pytest.mark.parametrize("ratio", [-0.1, 1.1, float("nan")])
def test_policy_rejects_bad_ratio(ratio) -> None:
    with pytest.raises(ValueError):
        RetryBudgetPolicy(max_retry_ratio=ratio)


def test_policy_accepts_ratio_boundaries() -> None:
    assert RetryBudgetPolicy(max_retry_ratio=0).max_retry_ratio == 0
    assert RetryBudgetPolicy(max_retry_ratio=1).max_retry_ratio == 1


@pytest.mark.parametrize("value", ["10", None, True])
def test_policy_rejects_non_numeric_window(value) -> None:
    with pytest.raises(TypeError):
        RetryBudgetPolicy(window_seconds=value)


@pytest.mark.parametrize("value", [0, -3])
def test_policy_rejects_bad_min_requests(value) -> None:
    with pytest.raises(ValueError):
        RetryBudgetPolicy(min_requests=value)


@pytest.mark.parametrize("value", [1.0, "3", True])
def test_policy_rejects_non_int_min_requests(value) -> None:
    with pytest.raises(TypeError):
        RetryBudgetPolicy(min_requests=value)


# --- observation validation ----------------------------------------------


def test_observation_validation() -> None:
    assert RetryObservation("svc", 0, False).timestamp == 0
    with pytest.raises(ValueError):
        RetryObservation("  ", 1.0, False)
    with pytest.raises(TypeError):
        RetryObservation(3, 1.0, False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RetryObservation("svc", -0.5, False)
    with pytest.raises(ValueError):
        RetryObservation("svc", float("nan"), False)
    with pytest.raises(TypeError):
        RetryObservation("svc", True, False)
    with pytest.raises(TypeError):
        RetryObservation("svc", 1.0, 1)  # type: ignore[arg-type]


# --- tracker: happy paths -------------------------------------------------


def test_tracker_default_policy_and_services_empty() -> None:
    tracker = RetryBudgetTracker()
    assert tracker.policy == RetryBudgetPolicy()
    assert tracker.services() == ()


def test_unknown_service_snapshot_is_empty_and_closed() -> None:
    snap = RetryBudgetTracker(_policy()).snapshot("missing", 5)
    assert snap == WindowSnapshot("missing", 5.0, 0, 0, 0.0, CircuitState.CLOSED)


def test_snapshot_counts_requests_and_retries() -> None:
    tracker = RetryBudgetTracker(_policy(max_retry_ratio=1.0))
    tracker.record("api", 1, False)
    tracker.record("api", 2, True)
    tracker.record("api", 3, True)
    snap = tracker.snapshot("api", 3)
    assert (snap.requests, snap.retries) == (3, 2)
    assert snap.retry_ratio == pytest.approx(2 / 3)
    assert snap.state is CircuitState.CLOSED


def test_circuit_opens_when_ratio_exceeds_threshold() -> None:
    tracker = RetryBudgetTracker(_policy())
    assert tracker.record("api", 1, False) is None
    transition = tracker.record("api", 2, True)
    # 1 retry out of 2 requests is exactly 0.5, which is not above 0.5
    assert transition is None
    transition = tracker.record("api", 3, True)
    assert transition == CircuitTransition("api", 3.0, CircuitState.CLOSED, CircuitState.OPEN)


def test_min_requests_gates_opening() -> None:
    tracker = RetryBudgetTracker(_policy(min_requests=3))
    assert tracker.record("api", 1, True) is None
    assert tracker.record("api", 2, True) is None
    transition = tracker.record("api", 3, True)
    assert transition is not None and transition.current is CircuitState.OPEN


def test_circuit_closes_when_retries_leave_window() -> None:
    tracker = RetryBudgetTracker(_policy(window_seconds=10))
    tracker.record("api", 0, True)
    opened = tracker.record("api", 1, True)
    assert opened is not None and opened.current is CircuitState.OPEN
    # at t=10 the retry at t=0 has expired: the window holds 1 retry of 2 requests (0.5)
    closed = tracker.record("api", 10, False)
    assert closed == CircuitTransition("api", 10.0, CircuitState.OPEN, CircuitState.CLOSED)
    # at t=11 the retry at t=1 has expired too, leaving only successes
    assert tracker.snapshot("api", 11).retries == 0


def test_window_boundary_is_half_open() -> None:
    tracker = RetryBudgetTracker(_policy(window_seconds=10, min_requests=1, max_retry_ratio=0))
    tracker.record("api", 0, True)
    # event at t=0 is exactly window_seconds old at now=10, so it is evicted
    assert tracker.snapshot("api", 10).requests == 0
    assert tracker.snapshot("api", 9.999).requests == 1


def test_zero_ratio_threshold_opens_on_any_retry() -> None:
    tracker = RetryBudgetTracker(_policy(max_retry_ratio=0, min_requests=1))
    transition = tracker.record("api", 1, True)
    assert transition is not None and transition.current is CircuitState.OPEN


def test_services_are_independent_and_sorted() -> None:
    tracker = RetryBudgetTracker(_policy(min_requests=1))
    tracker.record("zeta", 1, True)
    tracker.record("alpha", 1, False)
    assert tracker.services() == ("alpha", "zeta")
    assert tracker.snapshot("alpha", 1).state is CircuitState.CLOSED
    assert tracker.snapshot("zeta", 1).state is CircuitState.OPEN


def test_same_timestamp_records_are_allowed() -> None:
    tracker = RetryBudgetTracker(_policy(min_requests=1, max_retry_ratio=0))
    tracker.record("api", 5, False)
    tracker.record("api", 5, True)
    assert tracker.snapshot("api", 5).requests == 2


# --- tracker: error paths -------------------------------------------------


def test_record_rejects_out_of_order_timestamps() -> None:
    tracker = RetryBudgetTracker(_policy())
    tracker.record("api", 5, False)
    with pytest.raises(ValueError):
        tracker.record("api", 4.9, False)


def test_snapshot_rejects_now_before_last_record() -> None:
    tracker = RetryBudgetTracker(_policy())
    tracker.record("api", 5, False)
    with pytest.raises(ValueError):
        tracker.snapshot("api", 4)


def test_snapshot_rejects_bad_arguments() -> None:
    tracker = RetryBudgetTracker(_policy())
    with pytest.raises(ValueError):
        tracker.snapshot("", 1)
    with pytest.raises(TypeError):
        tracker.snapshot(None, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        tracker.snapshot("api", -1)


def test_record_rejects_bad_arguments() -> None:
    tracker = RetryBudgetTracker(_policy())
    with pytest.raises(ValueError):
        tracker.record(" ", 1, False)
    with pytest.raises(TypeError):
        tracker.record("api", "1", False)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        tracker.record("api", 1, 0)  # type: ignore[arg-type]


def test_tracker_rejects_non_policy() -> None:
    with pytest.raises(TypeError):
        RetryBudgetTracker({"window_seconds": 1})  # type: ignore[arg-type]


def test_failed_record_leaves_state_unchanged() -> None:
    tracker = RetryBudgetTracker(_policy(min_requests=1, max_retry_ratio=0))
    tracker.record("api", 5, False)
    with pytest.raises(ValueError):
        tracker.record("api", 1, True)
    assert tracker.snapshot("api", 5).requests == 1


# --- replay ---------------------------------------------------------------


def test_replay_empty_returns_empty_tuple() -> None:
    assert replay([]) == ()


def test_replay_is_order_independent() -> None:
    observations = [
        RetryObservation("api", 2, True),
        RetryObservation("api", 1, True),
        RetryObservation("web", 1, False),
        RetryObservation("api", 3, True),
    ]
    policy = _policy(min_requests=2, max_retry_ratio=0.5)
    forward = replay(observations, policy)
    backward = replay(list(reversed(observations)), policy)
    assert forward == backward
    assert forward == (CircuitTransition("api", 2.0, CircuitState.CLOSED, CircuitState.OPEN),)


def test_replay_rejects_malformed_items() -> None:
    with pytest.raises(TypeError):
        replay([("api", 1, True)])  # type: ignore[list-item]


def test_replay_uses_default_policy_when_none() -> None:
    observations = [RetryObservation("api", float(i), True) for i in range(10)]
    transitions = replay(observations)
    assert len(transitions) == 1
    assert transitions[0].current is CircuitState.OPEN
