import dataclasses

import pytest

from repo_ready.d28f_retry_budget_177 import (
    CIRCUIT_CLOSED,
    CIRCUIT_OPEN,
    RetryBudget,
    RetryEvent,
    ServicePolicy,
)


def policy(service="api", ratio=0.5, window=10.0, min_requests=1):
    return ServicePolicy(
        service=service,
        max_retry_ratio=ratio,
        window_seconds=window,
        min_requests=min_requests,
    )


def test_policy_fields_and_frozen():
    p = policy()
    assert (p.service, p.max_retry_ratio, p.window_seconds, p.min_requests) == (
        "api",
        0.5,
        10.0,
        1,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.service = "other"  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"service": ""},
        {"service": "   "},
        {"service": "a" * 129},
        {"service": "bad\x07name"},
        {"ratio": -0.1},
        {"ratio": 1.1},
        {"ratio": float("nan")},
        {"window": 0},
        {"window": -1.0},
        {"window": float("inf")},
        {"min_requests": 0},
    ],
)
def test_invalid_policy_values_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        policy(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"service": 7},
        {"ratio": "0.5"},
        {"ratio": True},
        {"window": None},
        {"min_requests": 1.0},
        {"min_requests": True},
    ],
)
def test_invalid_policy_types_raise_type_error(kwargs):
    with pytest.raises(TypeError):
        policy(**kwargs)


def test_policy_boundary_ratios_are_accepted():
    assert policy(ratio=0).max_retry_ratio == 0
    assert policy(ratio=1).max_retry_ratio == 1
    assert policy(service="a" * 128).service == "a" * 128


def test_empty_window_is_closed_with_zero_ratio():
    budget = RetryBudget([policy()])
    snap = budget.snapshot("api", 5.0)
    assert snap.requests == 0
    assert snap.retries == 0
    assert snap.retry_ratio == 0.0
    assert snap.circuit == CIRCUIT_CLOSED
    assert not snap.is_open


def test_ratio_and_counts_in_window():
    budget = RetryBudget([policy(ratio=0.9)])
    budget.record_many(
        [
            RetryEvent("api", 1.0),
            RetryEvent("api", 2.0, is_retry=True),
            RetryEvent("api", 3.0),
            RetryEvent("api", 4.0, is_retry=True),
        ]
    )
    snap = budget.snapshot("api", 4.0)
    assert (snap.requests, snap.retries) == (4, 2)
    assert snap.retry_ratio == 0.5
    assert snap.max_retry_ratio == 0.9
    assert snap.circuit == CIRCUIT_CLOSED


def test_circuit_opens_when_ratio_exceeds_budget():
    budget = RetryBudget([policy(ratio=0.5)])
    budget.record(RetryEvent("api", 1.0))
    budget.record(RetryEvent("api", 2.0, is_retry=True))
    assert budget.snapshot("api", 2.0).circuit == CIRCUIT_CLOSED
    budget.record(RetryEvent("api", 3.0, is_retry=True))
    snap = budget.snapshot("api", 3.0)
    assert snap.retry_ratio == pytest.approx(2 / 3)
    assert snap.circuit == CIRCUIT_OPEN
    assert snap.is_open


def test_ratio_equal_to_budget_stays_closed():
    budget = RetryBudget([policy(ratio=0.5)])
    budget.record(RetryEvent("api", 1.0))
    budget.record(RetryEvent("api", 2.0, is_retry=True))
    assert budget.snapshot("api", 2.0).circuit == CIRCUIT_CLOSED


def test_min_requests_prevents_early_trip():
    budget = RetryBudget([policy(ratio=0.5, min_requests=3)])
    budget.record(RetryEvent("api", 1.0, is_retry=True))
    budget.record(RetryEvent("api", 2.0, is_retry=True))
    assert budget.snapshot("api", 2.0).circuit == CIRCUIT_CLOSED
    budget.record(RetryEvent("api", 3.0, is_retry=True))
    assert budget.snapshot("api", 3.0).circuit == CIRCUIT_OPEN


def test_window_expiry_closes_circuit():
    budget = RetryBudget([policy(ratio=0.5, window=10.0)])
    budget.record(RetryEvent("api", 1.0, is_retry=True))
    assert budget.snapshot("api", 1.0).circuit == CIRCUIT_OPEN
    # Lower bound is exclusive: the event at t=1 leaves the window at now=11.
    snap = budget.snapshot("api", 11.0)
    assert snap.requests == 0
    assert snap.circuit == CIRCUIT_CLOSED


def test_window_keeps_event_just_inside_boundary():
    budget = RetryBudget([policy(ratio=0.5, window=10.0)])
    budget.record(RetryEvent("api", 1.0, is_retry=True))
    snap = budget.snapshot("api", 10.9)
    assert (snap.requests, snap.retries) == (1, 1)
    assert snap.circuit == CIRCUIT_OPEN


def test_zero_budget_opens_on_any_retry():
    budget = RetryBudget([policy(ratio=0.0)])
    budget.record(RetryEvent("api", 1.0))
    assert budget.snapshot("api", 1.0).circuit == CIRCUIT_CLOSED
    budget.record(RetryEvent("api", 2.0, is_retry=True))
    assert budget.snapshot("api", 2.0).circuit == CIRCUIT_OPEN


def test_services_are_isolated_and_sorted():
    budget = RetryBudget([policy("zeta", ratio=0.1), policy("alpha", ratio=0.1)])
    budget.record(RetryEvent("zeta", 1.0, is_retry=True))
    budget.record(RetryEvent("alpha", 1.0))
    assert budget.services() == ("alpha", "zeta")
    snaps = budget.snapshots(1.0)
    assert [s.service for s in snaps] == ["alpha", "zeta"]
    assert [s.circuit for s in snaps] == [CIRCUIT_CLOSED, CIRCUIT_OPEN]


def test_register_rejects_duplicates_and_wrong_types():
    budget = RetryBudget([policy()])
    with pytest.raises(ValueError):
        budget.register(policy())
    with pytest.raises(TypeError):
        budget.register("api")  # type: ignore[arg-type]


def test_unknown_service_raises_key_error():
    budget = RetryBudget()
    with pytest.raises(KeyError):
        budget.snapshot("missing", 1.0)
    with pytest.raises(KeyError):
        budget.record(RetryEvent("missing", 1.0))


def test_out_of_order_events_are_rejected():
    budget = RetryBudget([policy()])
    budget.record(RetryEvent("api", 5.0))
    budget.record(RetryEvent("api", 5.0))  # equal timestamps are allowed
    with pytest.raises(ValueError):
        budget.record(RetryEvent("api", 4.0))


def test_snapshot_before_last_event_is_rejected():
    budget = RetryBudget([policy()])
    budget.record(RetryEvent("api", 5.0))
    with pytest.raises(ValueError):
        budget.snapshot("api", 4.0)


@pytest.mark.parametrize("now", [-1.0, float("nan"), float("inf"), True, "1"])
def test_invalid_now_is_rejected(now):
    budget = RetryBudget([policy()])
    with pytest.raises((TypeError, ValueError)):
        budget.snapshot("api", now)


def test_invalid_event_fields_are_rejected():
    with pytest.raises(ValueError):
        RetryEvent("api", -1.0)
    with pytest.raises(ValueError):
        RetryEvent("api", float("nan"))
    with pytest.raises(TypeError):
        RetryEvent("api", "1.0")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        RetryEvent("api", 1.0, is_retry=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RetryEvent("", 1.0)


def test_record_rejects_non_event():
    budget = RetryBudget([policy()])
    with pytest.raises(TypeError):
        budget.record(("api", 1.0))  # type: ignore[arg-type]


def test_empty_budget_has_no_services():
    budget = RetryBudget()
    assert budget.services() == ()
    assert budget.snapshots(0.0) == ()


def test_record_many_stops_at_malformed_item_and_keeps_earlier_ones():
    budget = RetryBudget([policy(ratio=0.9)])
    with pytest.raises(TypeError):
        budget.record_many(
            [
                RetryEvent("api", 1.0),
                "not-an-event",  # type: ignore[list-item]
                RetryEvent("api", 2.0),
            ]
        )
    snap = budget.snapshot("api", 2.0)
    assert (snap.requests, snap.retries) == (1, 0)


def test_valid_record_after_refused_out_of_order_event_is_accepted():
    budget = RetryBudget([policy(ratio=0.5)])
    budget.record(RetryEvent("api", 5.0, is_retry=True))
    with pytest.raises(ValueError):
        budget.record(RetryEvent("api", 4.0, is_retry=True))
    budget.record(RetryEvent("api", 6.0))
    snap = budget.snapshot("api", 6.0)
    assert (snap.requests, snap.retries) == (2, 1)
    assert snap.retry_ratio == 0.5
    assert snap.circuit == CIRCUIT_CLOSED


def test_empty_record_many_is_a_no_op():
    budget = RetryBudget([policy()])
    budget.record_many([])
    assert budget.snapshot("api", 1.0).requests == 0


def test_min_requests_boundary_opens_at_exact_count():
    budget = RetryBudget([policy(ratio=0.5, min_requests=2)])
    budget.record(RetryEvent("api", 1.0, is_retry=True))
    assert budget.snapshot("api", 1.0).circuit == CIRCUIT_CLOSED
    budget.record(RetryEvent("api", 2.0, is_retry=True))
    assert budget.snapshot("api", 2.0).requests == 2
    assert budget.snapshot("api", 2.0).circuit == CIRCUIT_OPEN


def test_expiry_below_min_requests_closes_open_circuit():
    budget = RetryBudget([policy(ratio=0.5, window=10.0, min_requests=2)])
    budget.record(RetryEvent("api", 1.0, is_retry=True))
    budget.record(RetryEvent("api", 5.0, is_retry=True))
    assert budget.snapshot("api", 5.0).circuit == CIRCUIT_OPEN
    # At now=11.5 the cutoff is 1.5, so t=1 expires and only t=5 remains:
    # 1 request < min_requests.
    snap = budget.snapshot("api", 11.5)
    assert (snap.requests, snap.retries) == (1, 1)
    assert snap.circuit == CIRCUIT_CLOSED
