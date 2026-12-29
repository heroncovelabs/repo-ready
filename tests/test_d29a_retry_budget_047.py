import unittest

from repo_ready.d29a_retry_budget_047 import (
    CircuitTransition,
    RetryObservation,
    ServiceRetryBudget,
    evaluate_retry_budgets,
)


def budget(**overrides: object) -> ServiceRetryBudget:
    values: dict[str, object] = {
        "service": "api",
        "max_retry_ratio": 0.5,
        "window_seconds": 10,
        "min_requests": 4,
        "cooldown_seconds": 5,
    }
    values.update(overrides)
    return ServiceRetryBudget(**values)  # type: ignore[arg-type]


def obs(service: str, timestamp: object, retried: bool) -> RetryObservation:
    return RetryObservation(service, timestamp, retried)  # type: ignore[arg-type]


def run(budgets: list[ServiceRetryBudget], observations: list[RetryObservation]):
    return evaluate_retry_budgets(budgets, observations)


class TestServiceRetryBudget(unittest.TestCase):
    def test_normalises_numbers_to_float(self) -> None:
        b = budget(max_retry_ratio=1, window_seconds=2, cooldown_seconds=0)
        self.assertEqual(b.max_retry_ratio, 1.0)
        self.assertEqual(b.window_seconds, 2.0)
        self.assertEqual(b.cooldown_seconds, 0.0)
        self.assertIsInstance(b.window_seconds, float)

    def test_defaults(self) -> None:
        b = ServiceRetryBudget("svc", 0.2, 30)
        self.assertEqual(b.min_requests, 1)
        self.assertEqual(b.cooldown_seconds, 0.0)

    def test_empty_service_name_rejected(self) -> None:
        for bad in ("", "   "):
            with self.subTest(service=bad), self.assertRaises(ValueError):
                budget(service=bad)

    def test_service_wrong_type_rejected(self) -> None:
        for bad in (None, 1, b"api", ["api"]):
            with self.subTest(service=bad), self.assertRaises(TypeError):
                budget(service=bad)

    def test_ratio_must_be_in_unit_interval(self) -> None:
        for bad in (-0.1, 1.01, float("nan"), float("inf")):
            with self.subTest(ratio=bad), self.assertRaises(ValueError):
                budget(max_retry_ratio=bad)

    def test_ratio_boundaries_accepted(self) -> None:
        self.assertEqual(budget(max_retry_ratio=0).max_retry_ratio, 0.0)
        self.assertEqual(budget(max_retry_ratio=1).max_retry_ratio, 1.0)

    def test_ratio_wrong_type_rejected(self) -> None:
        for bad in (None, "0.5", True, [0.5]):
            with self.subTest(ratio=bad), self.assertRaises(TypeError):
                budget(max_retry_ratio=bad)

    def test_window_must_be_positive_and_finite(self) -> None:
        for bad in (0, -1, float("nan"), float("-inf")):
            with self.subTest(window=bad), self.assertRaises(ValueError):
                budget(window_seconds=bad)

    def test_window_too_large_integer_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            budget(window_seconds=10**400)

    def test_window_wrong_type_rejected(self) -> None:
        for bad in (None, "10", False):
            with self.subTest(window=bad), self.assertRaises(TypeError):
                budget(window_seconds=bad)

    def test_cooldown_must_be_non_negative(self) -> None:
        with self.assertRaises(ValueError):
            budget(cooldown_seconds=-1)
        with self.assertRaises(ValueError):
            budget(cooldown_seconds=float("nan"))
        with self.assertRaises(TypeError):
            budget(cooldown_seconds=None)

    def test_min_requests_must_be_positive_int(self) -> None:
        with self.assertRaises(ValueError):
            budget(min_requests=0)
        for bad in (1.0, True, None, "3"):
            with self.subTest(min_requests=bad), self.assertRaises(TypeError):
                budget(min_requests=bad)


class TestRetryObservation(unittest.TestCase):
    def test_timestamp_normalised_to_float(self) -> None:
        self.assertEqual(obs("a", 3, False).timestamp, 3.0)
        self.assertIsInstance(obs("a", 3, False).timestamp, float)

    def test_invalid_fields_rejected(self) -> None:
        with self.assertRaises(ValueError):
            obs("", 1, False)
        with self.assertRaises(TypeError):
            obs(None, 1, False)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            obs("a", True, False)
        with self.assertRaises(TypeError):
            obs("a", "1", False)
        with self.assertRaises(ValueError):
            obs("a", float("nan"), False)
        with self.assertRaises(ValueError):
            obs("a", float("inf"), False)
        with self.assertRaises(ValueError):
            obs("a", 10**400, False)

    def test_retried_must_be_bool(self) -> None:
        for bad in (1, 0, None, "yes", [True]):
            with self.subTest(retried=bad), self.assertRaises(TypeError):
                obs("a", 1, bad)  # type: ignore[arg-type]


class TestEvaluateEmptyAndBoundaryInputs(unittest.TestCase):
    def test_no_budgets_no_observations(self) -> None:
        self.assertEqual(run([], []), ())

    def test_budget_without_observations_is_closed_and_empty(self) -> None:
        (report,) = run([budget()], [])
        self.assertEqual(report.service, "api")
        self.assertEqual(report.state, "closed")
        self.assertEqual(report.window_requests, 0)
        self.assertEqual(report.window_retries, 0)
        self.assertEqual(report.retry_ratio, 0.0)
        self.assertEqual(report.transitions, ())

    def test_observations_without_budget_rejected(self) -> None:
        with self.assertRaises(ValueError):
            run([budget()], [obs("other", 1, False)])

    def test_duplicate_budget_rejected(self) -> None:
        with self.assertRaises(ValueError):
            run([budget(), budget(max_retry_ratio=0.1)], [])

    def test_accepts_tuples_and_generators(self) -> None:
        reports = run(tuple([budget()]), (o for o in [obs("api", 1, False)]))  # type: ignore[arg-type]
        self.assertEqual(reports[0].window_requests, 1)

    def test_budgets_wrong_container_rejected(self) -> None:
        for bad in (None, "api", b"api", {"api": budget()}, 5):
            with self.subTest(budgets=bad), self.assertRaises(TypeError):
                evaluate_retry_budgets(bad, [])  # type: ignore[arg-type]

    def test_budgets_wrong_items_rejected(self) -> None:
        for bad in (["api"], [None], [("api", 0.5, 10)]):
            with self.subTest(budgets=bad), self.assertRaises(TypeError):
                evaluate_retry_budgets(bad, [])  # type: ignore[arg-type]

    def test_observations_wrong_container_rejected(self) -> None:
        for bad in (None, "x", {"api": 1}, 3):
            with self.subTest(observations=bad), self.assertRaises(TypeError):
                evaluate_retry_budgets([budget()], bad)  # type: ignore[arg-type]

    def test_observations_wrong_items_rejected(self) -> None:
        for bad in ([("api", 1, False)], [None], [[obs("api", 1, False)]]):
            with self.subTest(observations=bad), self.assertRaises(TypeError):
                evaluate_retry_budgets([budget()], bad)  # type: ignore[arg-type]

    def test_list_holding_list_does_not_break_validation(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([budget()], [[1, 2]])  # type: ignore[list-item]


class TestSlidingWindow(unittest.TestCase):
    def test_ratio_reflects_window(self) -> None:
        # Budget 1.0 never opens; check the window arithmetic only.
        b = budget(max_retry_ratio=1.0, window_seconds=10, min_requests=1)
        observations = [obs("api", 0, True), obs("api", 1, False), obs("api", 2, False)]
        (report,) = run([b], observations)
        self.assertEqual(report.window_requests, 3)
        self.assertEqual(report.window_retries, 1)
        self.assertAlmostEqual(report.retry_ratio, 1 / 3)

    def test_old_attempts_expire_at_window_edge(self) -> None:
        # Window is (now - 10, now]; the attempt at t=0 expires at t=10.
        b = budget(max_retry_ratio=1.0, window_seconds=10, min_requests=1)
        (report,) = run([b], [obs("api", 0, True), obs("api", 10, False)])
        self.assertEqual(report.window_requests, 1)
        self.assertEqual(report.window_retries, 0)
        self.assertEqual(report.retry_ratio, 0.0)

    def test_attempt_just_inside_window_is_kept(self) -> None:
        b = budget(max_retry_ratio=1.0, window_seconds=10, min_requests=1)
        (report,) = run([b], [obs("api", 0, True), obs("api", 9.5, False)])
        self.assertEqual(report.window_requests, 2)
        self.assertEqual(report.window_retries, 1)

    def test_expired_retries_no_longer_count(self) -> None:
        b = budget(max_retry_ratio=1.0, window_seconds=5, min_requests=1)
        observations = [obs("api", 0, True), obs("api", 1, True), obs("api", 100, False)]
        (report,) = run([b], observations)
        self.assertEqual(report.window_retries, 0)
        self.assertEqual(report.window_requests, 1)


class TestCircuitTransitions(unittest.TestCase):
    def test_opens_when_ratio_exceeds_budget(self) -> None:
        # 3 of 4 attempts retried (> 0.5) once min_requests reached.
        observations = [
            obs("api", 1, False),
            obs("api", 2, True),
            obs("api", 3, True),
            obs("api", 4, True),
        ]
        (report,) = run([budget()], observations)
        self.assertEqual(report.state, "open")
        self.assertEqual(
            report.transitions, (CircuitTransition(4.0, "closed", "open"),)
        )

    def test_ratio_equal_to_budget_does_not_open(self) -> None:
        observations = [obs("api", 1, True), obs("api", 2, False), obs("api", 3, True), obs("api", 4, False)]
        (report,) = run([budget(max_retry_ratio=0.5)], observations)
        self.assertEqual(report.state, "closed")
        self.assertEqual(report.transitions, ())

    def test_min_requests_gates_opening(self) -> None:
        observations = [obs("api", 1, True), obs("api", 2, True), obs("api", 3, True)]
        (report,) = run([budget(min_requests=4)], observations)
        self.assertEqual(report.state, "closed")
        (report,) = run([budget(min_requests=3)], observations)
        self.assertEqual(report.state, "open")

    def test_zero_ratio_budget_opens_on_first_retry(self) -> None:
        (report,) = run([budget(max_retry_ratio=0, min_requests=1)], [obs("api", 1, True)])
        self.assertEqual(report.state, "open")

    def test_open_circuit_ignores_ratio_until_cooldown(self) -> None:
        observations = [obs("api", t, True) for t in (1, 2, 3, 4)]
        observations.append(obs("api", 5, True))  # still within cooldown (4 + 5 = 9)
        (report,) = run([budget()], observations)
        self.assertEqual(report.state, "open")
        self.assertEqual(len(report.transitions), 1)

    def test_cooldown_probe_success_closes_and_clears_window(self) -> None:
        observations = [obs("api", t, True) for t in (1, 2, 3, 4)]
        observations.append(obs("api", 9, False))  # cooldown elapsed at 9
        (report,) = run([budget()], observations)
        self.assertEqual(report.state, "closed")
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition(4.0, "closed", "open"),
                CircuitTransition(9.0, "open", "half_open"),
                CircuitTransition(9.0, "half_open", "closed"),
            ),
        )
        self.assertEqual(report.window_requests, 0)
        self.assertEqual(report.window_retries, 0)

    def test_cooldown_probe_retry_reopens(self) -> None:
        observations = [obs("api", t, True) for t in (1, 2, 3, 4)]
        observations.append(obs("api", 9, True))
        (report,) = run([budget()], observations)
        self.assertEqual(report.state, "open")
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition(4.0, "closed", "open"),
                CircuitTransition(9.0, "open", "half_open"),
                CircuitTransition(9.0, "half_open", "open"),
            ),
        )

    def test_reopened_circuit_waits_full_cooldown_again(self) -> None:
        observations = [obs("api", t, True) for t in (1, 2, 3, 4)]
        observations += [obs("api", 9, True), obs("api", 13, False)]
        (report,) = run([budget()], observations)
        # Re-opened at 9, so the cooldown runs until 14; the attempt at 13 is ignored.
        self.assertEqual(report.state, "open")
        self.assertEqual(
            report.transitions[-1], CircuitTransition(9.0, "half_open", "open")
        )
        self.assertEqual(len(report.transitions), 3)

    def test_reopened_circuit_closes_after_second_cooldown(self) -> None:
        observations = [obs("api", t, True) for t in (1, 2, 3, 4)]
        observations += [obs("api", 9, True), obs("api", 14, False)]
        (report,) = run([budget()], observations)
        self.assertEqual(report.state, "closed")
        self.assertEqual(report.transitions[-1], CircuitTransition(14.0, "half_open", "closed"))

    def test_zero_cooldown_probes_on_next_attempt(self) -> None:
        observations = [obs("api", 1, True), obs("api", 2, False)]
        (report,) = run([budget(max_retry_ratio=0, min_requests=1, cooldown_seconds=0)], observations)
        self.assertEqual(report.state, "closed")
        self.assertEqual(
            [t.to_state for t in report.transitions], ["open", "half_open", "closed"]
        )

    def test_services_are_independent(self) -> None:
        budgets = [budget(service="a"), budget(service="b")]
        observations = [obs("a", t, True) for t in (1, 2, 3, 4)]
        observations.append(obs("b", 1, False))
        reports = run(budgets, observations)
        states = {r.service: r.state for r in reports}
        self.assertEqual(states, {"a": "open", "b": "closed"})


class TestDeterminism(unittest.TestCase):
    def test_reports_sorted_by_service(self) -> None:
        budgets = [budget(service="zeta"), budget(service="alpha"), budget(service="mid")]
        reports = run(budgets, [])
        self.assertEqual([r.service for r in reports], ["alpha", "mid", "zeta"])

    def test_input_order_does_not_change_result(self) -> None:
        budgets = [budget(service="a"), budget(service="b")]
        observations = [
            obs("a", 1, True),
            obs("b", 1, True),
            obs("a", 2, True),
            obs("a", 3, True),
            obs("a", 4, True),
            obs("b", 2, False),
        ]
        forward = run(budgets, observations)
        backward = run(list(reversed(budgets)), list(reversed(observations)))
        self.assertEqual(forward, backward)

    def test_same_timestamp_ties_resolved_consistently(self) -> None:
        b = budget(max_retry_ratio=0.0, min_requests=1)
        forward = run([b], [obs("api", 1, False), obs("api", 1, True)])
        backward = run([b], [obs("api", 1, True), obs("api", 1, False)])
        self.assertEqual(forward, backward)

    def test_repeated_evaluation_is_identical(self) -> None:
        b = budget()
        observations = [obs("api", t, t % 2 == 0) for t in range(12)]
        self.assertEqual(run([b], observations), run([b], observations))

    def test_large_integer_timestamps_are_exact(self) -> None:
        big = 2**53 - 2
        b = budget(max_retry_ratio=1.0, window_seconds=10, min_requests=1)
        (report,) = run([b], [obs("api", big, True), obs("api", big + 1, False)])
        self.assertEqual(report.window_requests, 2)


if __name__ == "__main__":
    unittest.main()
