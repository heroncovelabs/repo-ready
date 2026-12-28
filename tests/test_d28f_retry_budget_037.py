import dataclasses

import pytest

from repo_ready.d28f_retry_budget_037 import (
    BudgetStatus,
    RetryBudgetPolicy,
    RetryObservation,
    evaluate_budget,
    evaluate_budgets,
    sliding_window,
)


def obs(service, timestamp, is_retry=False):
    return RetryObservation(service=service, timestamp=timestamp, is_retry=is_retry)


def policy(service="api", window=10.0, ratio=0.5, min_requests=1):
    return RetryBudgetPolicy(
        service=service,
        window_seconds=window,
        max_retry_ratio=ratio,
        min_requests=min_requests,
    )


# --- RetryObservation / RetryBudgetPolicy validation ---


def test_observation_rejects_bad_fields():
    with pytest.raises(TypeError):
        RetryObservation(service=1, timestamp=0, is_retry=False)
    with pytest.raises(ValueError):
        RetryObservation(service="  ", timestamp=0, is_retry=False)
    with pytest.raises(TypeError):
        RetryObservation(service="api", timestamp=True, is_retry=False)
    with pytest.raises(ValueError):
        RetryObservation(service="api", timestamp=-0.1, is_retry=False)
    with pytest.raises(ValueError):
        RetryObservation(service="api", timestamp=float("nan"), is_retry=False)
    with pytest.raises(TypeError):
        RetryObservation(service="api", timestamp=1, is_retry=1)


def test_observation_accepts_zero_timestamp():
    assert obs("api", 0).timestamp == 0


def test_policy_validation_errors():
    with pytest.raises(TypeError):
        RetryBudgetPolicy(service=None, window_seconds=1, max_retry_ratio=0.5)
    with pytest.raises(ValueError):
        RetryBudgetPolicy(service="", window_seconds=1, max_retry_ratio=0.5)
    with pytest.raises(TypeError):
        RetryBudgetPolicy(service="api", window_seconds="1", max_retry_ratio=0.5)
    with pytest.raises(ValueError):
        RetryBudgetPolicy(service="api", window_seconds=0, max_retry_ratio=0.5)
    with pytest.raises(ValueError):
        RetryBudgetPolicy(service="api", window_seconds=float("inf"), max_retry_ratio=0.5)
    with pytest.raises(ValueError):
        RetryBudgetPolicy(service="api", window_seconds=1, max_retry_ratio=1.1)
    with pytest.raises(ValueError):
        RetryBudgetPolicy(service="api", window_seconds=1, max_retry_ratio=-0.1)
    with pytest.raises(TypeError):
        RetryBudgetPolicy(service="api", window_seconds=1, max_retry_ratio=True)
    with pytest.raises(TypeError):
        RetryBudgetPolicy(service="api", window_seconds=1, max_retry_ratio=0.5, min_requests=1.0)
    with pytest.raises(ValueError):
        RetryBudgetPolicy(service="api", window_seconds=1, max_retry_ratio=0.5, min_requests=0)


def test_policy_ratio_boundaries_are_accepted():
    assert policy(ratio=0).max_retry_ratio == 0
    assert policy(ratio=1).max_retry_ratio == 1


# --- sliding_window ---


def test_sliding_window_empty_input():
    assert sliding_window([], now=5, window_seconds=2) == ()


def test_sliding_window_bounds_are_half_open():
    items = [obs("api", 3.0), obs("api", 4.0), obs("api", 5.0)]
    # window (3, 5]: 3.0 excluded, 4.0 and 5.0 included
    result = sliding_window(items, now=5.0, window_seconds=2.0)
    assert [item.timestamp for item in result] == [4.0, 5.0]


def test_sliding_window_sorts_deterministically():
    items = [
        obs("b", 1.0, True),
        obs("a", 1.0, True),
        obs("a", 1.0, False),
        obs("a", 0.5),
    ]
    result = sliding_window(items, now=1.0, window_seconds=10)
    assert result == (
        obs("a", 0.5),
        obs("a", 1.0, False),
        obs("a", 1.0, True),
        obs("b", 1.0, True),
    )


def test_sliding_window_rejects_future_observation():
    with pytest.raises(ValueError):
        sliding_window([obs("api", 6.0)], now=5, window_seconds=2)


def test_sliding_window_rejects_bad_arguments():
    with pytest.raises(TypeError):
        sliding_window([], now="5", window_seconds=2)
    with pytest.raises(ValueError):
        sliding_window([], now=-1, window_seconds=2)
    with pytest.raises(ValueError):
        sliding_window([], now=5, window_seconds=0)
    with pytest.raises(TypeError):
        sliding_window([object()], now=5, window_seconds=2)


# --- evaluate_budget ---


def test_evaluate_budget_empty_window_is_closed():
    status = evaluate_budget(policy(), [], now=100)
    assert status == BudgetStatus(
        service="api",
        now=100.0,
        window_seconds=10.0,
        requests=0,
        retries=0,
        retry_ratio=0.0,
        circuit_open=False,
    )


def test_evaluate_budget_counts_only_window_and_service():
    items = [
        obs("api", 1.0, True),  # outside window (now=20, window=10)
        obs("api", 15.0, True),
        obs("api", 18.0, False),
        obs("api", 20.0, False),
        obs("other", 19.0, True),
    ]
    status = evaluate_budget(policy(ratio=0.5), items, now=20)
    assert status.requests == 3
    assert status.retries == 1
    assert status.retry_ratio == pytest.approx(1 / 3)
    assert status.circuit_open is False


def test_ratio_equal_to_budget_keeps_circuit_closed():
    items = [obs("api", 1.0, True), obs("api", 2.0, False)]
    status = evaluate_budget(policy(ratio=0.5), items, now=3)
    assert status.retry_ratio == 0.5
    assert status.circuit_open is False


def test_ratio_above_budget_opens_circuit():
    items = [obs("api", 1.0, True), obs("api", 2.0, True), obs("api", 3.0, False)]
    status = evaluate_budget(policy(ratio=0.5), items, now=3)
    assert status.requests == 3
    assert status.retries == 2
    assert status.circuit_open is True


def test_min_requests_keeps_circuit_closed_below_threshold():
    items = [obs("api", 1.0, True), obs("api", 2.0, True)]
    status = evaluate_budget(policy(ratio=0.5, min_requests=3), items, now=3)
    assert status.retry_ratio == 1.0
    assert status.circuit_open is False
    items.append(obs("api", 2.5, False))
    assert evaluate_budget(policy(ratio=0.5, min_requests=3), items, now=3).circuit_open is True


def test_zero_budget_opens_on_any_retry():
    status = evaluate_budget(policy(ratio=0), [obs("api", 1.0, True)], now=1)
    assert status.circuit_open is True
    status = evaluate_budget(policy(ratio=0), [obs("api", 1.0, False)], now=1)
    assert status.circuit_open is False


def test_circuit_closes_when_old_retries_leave_window():
    p = policy(window=5, ratio=0.5)
    items = [obs("api", 1.0, True), obs("api", 2.0, True)]
    assert evaluate_budget(p, items, now=2).circuit_open is True
    assert evaluate_budget(p, items, now=6).circuit_open is True
    assert evaluate_budget(p, items, now=7).circuit_open is False


def test_evaluate_budget_is_deterministic_and_frozen():
    items = [obs("api", 1.0, True), obs("api", 2.0, False)]
    first = evaluate_budget(policy(), items, now=3)
    assert evaluate_budget(policy(), list(reversed(items)), now=3) == first
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.requests = 0  # type: ignore[misc]


def test_evaluate_budget_rejects_bad_types():
    with pytest.raises(TypeError):
        evaluate_budget("api", [], now=1)
    with pytest.raises(TypeError):
        evaluate_budget(policy(), ["not-an-observation"], now=1)
    with pytest.raises(ValueError):
        evaluate_budget(policy(), [obs("api", 9.0)], now=1)


# --- evaluate_budgets ---


def test_evaluate_budgets_sorted_by_service_and_ignores_unknown():
    policies = [policy("web", ratio=0.5), policy("api", ratio=0.5)]
    items = [
        obs("web", 1.0, True),
        obs("api", 1.0, False),
        obs("billing", 1.0, True),
    ]
    statuses = evaluate_budgets(policies, items, now=2)
    assert [status.service for status in statuses] == ["api", "web"]
    assert statuses[0].requests == 1 and statuses[0].circuit_open is False
    assert statuses[1].requests == 1 and statuses[1].circuit_open is True


def test_evaluate_budgets_empty_inputs():
    assert evaluate_budgets([], [obs("api", 1.0)], now=2) == ()
    statuses = evaluate_budgets([policy()], [], now=2)
    assert len(statuses) == 1
    assert statuses[0].requests == 0


def test_one_malformed_item_among_valid_ones_is_rejected():
    items = [obs("api", 1.0, True), ("api", 2.0, False), obs("api", 3.0, False)]
    with pytest.raises(TypeError):
        evaluate_budget(policy(), items, now=4)
    with pytest.raises(TypeError):
        evaluate_budgets([policy()], items, now=4)


def test_non_finite_now_is_rejected():
    with pytest.raises(ValueError):
        sliding_window([], now=float("inf"), window_seconds=2)
    with pytest.raises(ValueError):
        evaluate_budget(policy(), [], now=float("nan"))


def test_observation_at_exact_window_start_is_excluded_and_at_now_included():
    items = [obs("api", 8.0, True), obs("api", 10.0, False)]
    status = evaluate_budget(policy(window=2.0, ratio=0.5), items, now=10.0)
    assert status.requests == 1
    assert status.retries == 0
    assert status.circuit_open is False


def test_evaluate_budgets_rejects_duplicates_and_bad_items():
    with pytest.raises(ValueError):
        evaluate_budgets([policy("api"), policy("api", ratio=0.1)], [], now=1)
    with pytest.raises(TypeError):
        evaluate_budgets(["api"], [], now=1)
    with pytest.raises(TypeError):
        evaluate_budgets([policy()], [("api", 1.0, True)], now=1)
