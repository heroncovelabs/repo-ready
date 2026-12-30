import dataclasses
import unittest

from repo_ready.d30a_retry_budget_077 import (
    CircuitState,
    ErrorBudget,
    RetryBudgetReport,
    RetryObservation,
    evaluate_retry_budgets,
)

CLOSED = CircuitState.CLOSED
OPEN = CircuitState.OPEN
HALF_OPEN = CircuitState.HALF_OPEN


def budget(
    service: str = "svc",
    max_retry_ratio: float = 0.2,
    window_s: float = 10.0,
    min_requests: int = 5,
    cooldown_s: float = 5.0,
) -> ErrorBudget:
    return ErrorBudget(
        service=service,
        max_retry_ratio=max_retry_ratio,
        window_s=window_s,
        min_requests=min_requests,
        cooldown_s=cooldown_s,
    )


def obs(
    t: float,
    requests: int,
    retries: int,
    service: str = "svc",
) -> RetryObservation:
    return RetryObservation(
        service=service, timestamp_s=t, requests=requests, retries=retries
    )


def states_of(report: RetryBudgetReport, service: str = "svc") -> list[tuple]:
    return [
        (t.from_state, t.to_state, t.at_s)
        for t in report.transitions
        if t.service == service
    ]


class TestHappyPaths(unittest.TestCase):
    def test_under_budget_stays_closed(self) -> None:
        report = evaluate_retry_budgets(
            [obs(1, 10, 1), obs(2, 10, 2)], [budget()], now_s=2
        )
        status = report.services[0]
        self.assertEqual(status.state, CLOSED)
        self.assertEqual(report.transitions, ())
        self.assertEqual(status.window_requests, 20)
        self.assertEqual(status.window_retries, 3)
        self.assertAlmostEqual(status.window_ratio, 0.15)

    def test_breach_opens_circuit_at_breaching_timestamp(self) -> None:
        report = evaluate_retry_budgets(
            [obs(1, 10, 1), obs(2, 10, 9)], [budget()], now_s=2
        )
        self.assertEqual(report.services[0].state, OPEN)
        self.assertEqual(states_of(report), [(CLOSED, OPEN, 2)])
        transition = report.transitions[0]
        self.assertEqual(transition.window_requests, 20)
        self.assertEqual(transition.window_retries, 10)
        self.assertAlmostEqual(transition.window_ratio, 0.5)

    def test_open_moves_to_half_open_after_cooldown(self) -> None:
        report = evaluate_retry_budgets(
            [obs(0, 10, 10)], [budget(cooldown_s=5.0, window_s=100.0)], now_s=5
        )
        self.assertEqual(report.services[0].state, HALF_OPEN)
        self.assertEqual(states_of(report), [(CLOSED, OPEN, 0), (OPEN, HALF_OPEN, 5)])

    def test_half_open_closes_after_healthy_probe(self) -> None:
        report = evaluate_retry_budgets(
            [obs(0, 10, 10), obs(6, 5, 0)],
            [budget(cooldown_s=5.0, window_s=100.0)],
            now_s=6,
        )
        self.assertEqual(report.services[0].state, CLOSED)
        self.assertEqual(
            states_of(report),
            [(CLOSED, OPEN, 0), (OPEN, HALF_OPEN, 5), (HALF_OPEN, CLOSED, 6)],
        )

    def test_half_open_reopens_on_breaching_probe(self) -> None:
        report = evaluate_retry_budgets(
            [obs(0, 10, 10), obs(6, 5, 5)],
            [budget(cooldown_s=5.0, window_s=100.0)],
            now_s=6,
        )
        self.assertEqual(report.services[0].state, OPEN)
        self.assertEqual(
            states_of(report),
            [(CLOSED, OPEN, 0), (OPEN, HALF_OPEN, 5), (HALF_OPEN, OPEN, 6)],
        )

    def test_half_open_probe_ignores_pre_cooldown_window(self) -> None:
        # The breach at t=0 is still inside the window at t=6, but the probe
        # window was cleared, so the healthy probe closes the circuit.
        report = evaluate_retry_budgets(
            [obs(0, 10, 10), obs(6, 5, 0)],
            [budget(cooldown_s=5.0, window_s=100.0)],
            now_s=6,
        )
        self.assertEqual(report.services[0].state, CLOSED)

    def test_zero_cooldown_probes_on_next_observation(self) -> None:
        report = evaluate_retry_budgets(
            [obs(0, 10, 10), obs(1, 5, 0)],
            [budget(cooldown_s=0.0, window_s=100.0)],
            now_s=1,
        )
        self.assertEqual(
            states_of(report),
            [(CLOSED, OPEN, 0), (OPEN, HALF_OPEN, 0), (HALF_OPEN, CLOSED, 1)],
        )

    def test_window_slides_and_old_retries_expire(self) -> None:
        report = evaluate_retry_budgets(
            [obs(0, 10, 4), obs(5, 10, 4), obs(20, 10, 0)],
            [budget(window_s=10.0, max_retry_ratio=0.5)],
            now_s=20,
        )
        status = report.services[0]
        # Only t=20 lies in the window (10, 20]; the earlier retries expired.
        self.assertEqual(report.transitions, ())
        self.assertEqual(status.window_requests, 10)
        self.assertEqual(status.window_retries, 0)

    def test_expired_breach_does_not_count_after_window_moves_on(self) -> None:
        report = evaluate_retry_budgets(
            [obs(0, 10, 10), obs(20, 10, 0)],
            [budget(window_s=10.0, cooldown_s=100.0)],
            now_s=20,
        )
        # The breach opened the circuit; the old window no longer holds it.
        self.assertEqual(states_of(report), [(CLOSED, OPEN, 0)])
        self.assertEqual(report.services[0].window_retries, 0)

    def test_window_lower_bound_is_exclusive(self) -> None:
        report = evaluate_retry_budgets(
            [obs(0, 5, 5), obs(10, 5, 0)], [budget(window_s=10.0)], now_s=10
        )
        # At t=10 the window is (0, 10], so the t=0 observation is excluded.
        self.assertEqual(report.services[0].window_requests, 5)

    def test_budget_remaining_goes_negative_when_spent(self) -> None:
        report = evaluate_retry_budgets(
            [obs(1, 10, 4)], [budget(max_retry_ratio=0.2, min_requests=100)], now_s=1
        )
        self.assertAlmostEqual(report.services[0].budget_remaining, 2.0 - 4)

    def test_services_are_reported_sorted_by_name(self) -> None:
        report = evaluate_retry_budgets(
            [obs(1, 10, 10, service="beta"), obs(1, 10, 0, service="alpha")],
            [budget(service="beta"), budget(service="alpha")],
            now_s=1,
        )
        self.assertEqual([s.service for s in report.services], ["alpha", "beta"])
        self.assertEqual(report.services[0].state, CLOSED)
        self.assertEqual(report.services[1].state, OPEN)
        self.assertEqual([t.service for t in report.transitions], ["beta"])

    def test_result_is_independent_of_input_order(self) -> None:
        records = [obs(1, 10, 1), obs(2, 10, 9), obs(2, 3, 0), obs(7, 5, 0)]
        budgets = [budget(cooldown_s=2.0)]
        forward = evaluate_retry_budgets(records, budgets, now_s=8)
        backward = evaluate_retry_budgets(list(reversed(records)), budgets, now_s=8)
        self.assertEqual(forward, backward)

    def test_same_timestamp_records_are_grouped(self) -> None:
        # Two records at t=1 breach together; neither alone reaches the ratio.
        report = evaluate_retry_budgets(
            [obs(1, 5, 0), obs(1, 5, 5)], [budget()], now_s=1
        )
        self.assertEqual(states_of(report), [(CLOSED, OPEN, 1)])


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_no_budgets_and_no_observations(self) -> None:
        report = evaluate_retry_budgets([], [], now_s=0)
        self.assertEqual(report.services, ())
        self.assertEqual(report.transitions, ())

    def test_budget_without_observations_is_closed_and_empty(self) -> None:
        report = evaluate_retry_budgets([], [budget()], now_s=3)
        status = report.services[0]
        self.assertEqual(status.state, CLOSED)
        self.assertEqual(status.window_requests, 0)
        self.assertIsNone(status.window_ratio)
        self.assertEqual(status.budget_remaining, 0.0)

    def test_zero_request_observation_has_no_ratio(self) -> None:
        report = evaluate_retry_budgets([obs(1, 0, 0)], [budget()], now_s=1)
        self.assertIsNone(report.services[0].window_ratio)
        self.assertEqual(report.services[0].state, CLOSED)

    def test_ratio_equal_to_budget_is_not_a_breach(self) -> None:
        report = evaluate_retry_budgets(
            [obs(1, 10, 2)], [budget(max_retry_ratio=0.2)], now_s=1
        )
        self.assertEqual(report.services[0].state, CLOSED)

    def test_ratio_just_above_budget_is_a_breach(self) -> None:
        report = evaluate_retry_budgets(
            [obs(1, 10, 3)], [budget(max_retry_ratio=0.2)], now_s=1
        )
        self.assertEqual(report.services[0].state, OPEN)

    def test_min_requests_gates_breach(self) -> None:
        report = evaluate_retry_budgets(
            [obs(1, 4, 4)], [budget(min_requests=5)], now_s=1
        )
        self.assertEqual(report.services[0].state, CLOSED)
        report = evaluate_retry_budgets(
            [obs(1, 5, 5)], [budget(min_requests=5)], now_s=1
        )
        self.assertEqual(report.services[0].state, OPEN)

    def test_max_ratio_one_never_breaches(self) -> None:
        report = evaluate_retry_budgets(
            [obs(1, 10, 10)], [budget(max_retry_ratio=1.0)], now_s=1
        )
        self.assertEqual(report.services[0].state, CLOSED)

    def test_accepts_int_timestamps_and_floats_mixed(self) -> None:
        report = evaluate_retry_budgets([obs(1, 10, 0)], [budget(window_s=2)], now_s=1.5)
        self.assertEqual(report.services[0].window_requests, 10)

    def test_sequences_may_be_tuples(self) -> None:
        report = evaluate_retry_budgets((obs(1, 1, 0),), (budget(),), now_s=1)
        self.assertEqual(report.services[0].window_requests, 1)


class TestRecordValidation(unittest.TestCase):
    def test_observation_rejects_wrong_types(self) -> None:
        cases = [
            dict(service=None, timestamp_s=1, requests=1, retries=0),
            dict(service=b"svc", timestamp_s=1, requests=1, retries=0),
            dict(service="svc", timestamp_s="1", requests=1, retries=0),
            dict(service="svc", timestamp_s=True, requests=1, retries=0),
            dict(service="svc", timestamp_s=1, requests=1.0, retries=0),
            dict(service="svc", timestamp_s=1, requests=True, retries=0),
            dict(service="svc", timestamp_s=1, requests=1, retries=[0]),
            dict(service="svc", timestamp_s=1, requests=1, retries=None),
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(TypeError):
                    RetryObservation(**kwargs)

    def test_observation_rejects_bad_values(self) -> None:
        cases = [
            dict(service="", timestamp_s=1, requests=1, retries=0),
            dict(service="   ", timestamp_s=1, requests=1, retries=0),
            dict(service="svc", timestamp_s=float("nan"), requests=1, retries=0),
            dict(service="svc", timestamp_s=float("inf"), requests=1, retries=0),
            dict(service="svc", timestamp_s=10**400, requests=1, retries=0),
            dict(service="svc", timestamp_s=1, requests=-1, retries=0),
            dict(service="svc", timestamp_s=1, requests=1, retries=-1),
            dict(service="svc", timestamp_s=1, requests=1, retries=2),
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    RetryObservation(**kwargs)

    def test_observation_accepts_boundary_values(self) -> None:
        record = RetryObservation(service="s", timestamp_s=0, requests=0, retries=0)
        self.assertEqual(record.requests, 0)
        record = RetryObservation(service="s", timestamp_s=-1.5, requests=3, retries=3)
        self.assertEqual(record.retries, 3)

    def test_budget_rejects_wrong_types(self) -> None:
        cases = [
            dict(service=1, max_retry_ratio=0.5, window_s=1, min_requests=1, cooldown_s=0),
            dict(service="s", max_retry_ratio="0.5", window_s=1, min_requests=1, cooldown_s=0),
            dict(service="s", max_retry_ratio=True, window_s=1, min_requests=1, cooldown_s=0),
            dict(service="s", max_retry_ratio=0.5, window_s=None, min_requests=1, cooldown_s=0),
            dict(service="s", max_retry_ratio=0.5, window_s=1, min_requests=1.0, cooldown_s=0),
            dict(service="s", max_retry_ratio=0.5, window_s=1, min_requests=False, cooldown_s=0),
            dict(service="s", max_retry_ratio=0.5, window_s=1, min_requests=1, cooldown_s="0"),
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(TypeError):
                    ErrorBudget(**kwargs)

    def test_budget_rejects_bad_values(self) -> None:
        cases = [
            dict(service="", max_retry_ratio=0.5, window_s=1, min_requests=1, cooldown_s=0),
            dict(service="s", max_retry_ratio=0.0, window_s=1, min_requests=1, cooldown_s=0),
            dict(service="s", max_retry_ratio=-0.1, window_s=1, min_requests=1, cooldown_s=0),
            dict(service="s", max_retry_ratio=1.5, window_s=1, min_requests=1, cooldown_s=0),
            dict(service="s", max_retry_ratio=float("nan"), window_s=1, min_requests=1, cooldown_s=0),
            dict(service="s", max_retry_ratio=0.5, window_s=0, min_requests=1, cooldown_s=0),
            dict(service="s", max_retry_ratio=0.5, window_s=float("inf"), min_requests=1, cooldown_s=0),
            dict(service="s", max_retry_ratio=0.5, window_s=10**400, min_requests=1, cooldown_s=0),
            dict(service="s", max_retry_ratio=0.5, window_s=1, min_requests=0, cooldown_s=0),
            dict(service="s", max_retry_ratio=0.5, window_s=1, min_requests=-3, cooldown_s=0),
            dict(service="s", max_retry_ratio=0.5, window_s=1, min_requests=1, cooldown_s=-1),
            dict(service="s", max_retry_ratio=0.5, window_s=1, min_requests=1, cooldown_s=float("nan")),
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    ErrorBudget(**kwargs)

    def test_budget_accepts_boundary_values(self) -> None:
        record = ErrorBudget(
            service="s", max_retry_ratio=1, window_s=1e-9, min_requests=1, cooldown_s=0
        )
        self.assertEqual(record.max_retry_ratio, 1)

    def test_records_are_frozen(self) -> None:
        record = obs(1, 1, 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            record.requests = 2  # type: ignore[misc]


class TestCollectionValidation(unittest.TestCase):
    def test_observations_must_be_a_sequence_of_records(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets("abc", [budget()], now_s=1)
        with self.assertRaises(TypeError):
            evaluate_retry_budgets({"svc": 1}, [budget()], now_s=1)
        with self.assertRaises(TypeError):
            evaluate_retry_budgets(None, [budget()], now_s=1)  # type: ignore[arg-type]

    def test_observations_reject_non_records(self) -> None:
        bad = [
            [{"service": "svc", "timestamp_s": 1, "requests": 1, "retries": 0}],
            [["svc", 1, 1, 0]],
            [None],
        ]
        for observations in bad:
            with self.subTest(observations=observations):
                with self.assertRaises(TypeError):
                    evaluate_retry_budgets(observations, [budget()], now_s=1)

    def test_budgets_must_be_a_sequence_of_budget_records(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], "svc", now_s=1)
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], [{"service": "svc"}], now_s=1)
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], [None], now_s=1)

    def test_observation_for_unknown_service_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([obs(1, 1, 0, service="other")], [budget()], now_s=1)
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([obs(1, 1, 0)], [], now_s=1)

    def test_duplicate_budget_for_service_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [budget(), budget()], now_s=1)

    def test_observation_after_now_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([obs(5, 1, 0)], [budget()], now_s=4)

    def test_now_must_be_finite_number(self) -> None:
        for now in (None, "1", True, float("nan"), float("-inf"), 10**400):
            with self.subTest(now=now):
                with self.assertRaises((TypeError, ValueError)):
                    evaluate_retry_budgets([], [budget()], now_s=now)  # type: ignore[arg-type]

    def test_error_messages_do_not_echo_values(self) -> None:
        secret = "secret-value-123"
        with self.assertRaises(ValueError) as ctx:
            RetryObservation(service=secret + " ", timestamp_s=1, requests=-1, retries=0)
        self.assertNotIn(secret, str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            evaluate_retry_budgets([obs(1, 1, 0, service=secret)], [budget()], now_s=1)
        self.assertNotIn(secret, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
