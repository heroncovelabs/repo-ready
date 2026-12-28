import unittest

from repo_ready.d28f_retry_budget_117 import (
    Attempt,
    BudgetState,
    CircuitState,
    ServiceBudget,
    evaluate_retry_budget,
)


def budget(service="api", ratio=0.5, window=10.0, min_requests=1):
    return ServiceBudget(
        service=service,
        max_retry_ratio=ratio,
        window_seconds=window,
        min_requests=min_requests,
    )


def att(service="api", ts=1.0, retry=False):
    return Attempt(service=service, timestamp=ts, is_retry=retry)


class TestAttemptValidation(unittest.TestCase):
    def test_valid_attempt_normalizes_int_timestamp(self) -> None:
        a = Attempt(service="api", timestamp=3, is_retry=True)
        self.assertIsInstance(a.timestamp, float)
        self.assertEqual(a.timestamp, 3.0)

    def test_rejects_empty_or_non_string_service(self) -> None:
        for service in ("", None, 1, b"api", ["api"]):
            with self.subTest(service=service):
                with self.assertRaises(ValueError):
                    att(service=service)

    def test_rejects_bad_timestamp(self) -> None:
        for ts in (True, "1", None, float("nan"), float("inf"), 2**60, [1.0]):
            with self.subTest(ts=ts):
                with self.assertRaises(ValueError):
                    att(ts=ts)

    def test_rejects_non_bool_retry_flag(self) -> None:
        for flag in (0, 1, None, "yes", [True]):
            with self.subTest(flag=flag):
                with self.assertRaises(ValueError):
                    att(retry=flag)


class TestServiceBudgetValidation(unittest.TestCase):
    def test_valid_budget(self) -> None:
        b = budget(ratio=1, window=5)
        self.assertEqual(b.max_retry_ratio, 1.0)
        self.assertEqual(b.window_seconds, 5.0)
        self.assertEqual(b.min_requests, 1)

    def test_rejects_ratio_out_of_range(self) -> None:
        for ratio in (0, 0.0, -0.1, 1.0001, 2, True, None, "0.5", float("nan"), float("inf")):
            with self.subTest(ratio=ratio):
                with self.assertRaises(ValueError):
                    budget(ratio=ratio)

    def test_rejects_bad_window(self) -> None:
        for window in (0, -1, 0.0, True, None, float("nan"), float("-inf"), 2**60):
            with self.subTest(window=window):
                with self.assertRaises(ValueError):
                    budget(window=window)

    def test_rejects_bad_min_requests(self) -> None:
        for mins in (0, -3, 1.0, True, None, "2"):
            with self.subTest(min_requests=mins):
                with self.assertRaises(ValueError):
                    budget(min_requests=mins)

    def test_rejects_bad_service(self) -> None:
        for service in ("", None, 3):
            with self.subTest(service=service):
                with self.assertRaises(ValueError):
                    budget(service=service)


class TestEvaluateHappyPaths(unittest.TestCase):
    def test_empty_inputs_return_empty_tuple(self) -> None:
        self.assertEqual(evaluate_retry_budget([], [], 0), ())

    def test_budget_without_attempts_is_closed_with_zero_ratio(self) -> None:
        (state,) = evaluate_retry_budget([budget(min_requests=1)], [], 10)
        self.assertEqual(state.state, CircuitState.CLOSED)
        self.assertFalse(state.is_open)
        self.assertEqual(state.total_requests, 0)
        self.assertEqual(state.retry_ratio, 0.0)

    def test_opens_when_retry_ratio_exceeds_budget(self) -> None:
        attempts = [att(ts=1, retry=True), att(ts=2, retry=True), att(ts=3)]
        (state,) = evaluate_retry_budget([budget(ratio=0.5)], attempts, 5)
        self.assertEqual(state.state, CircuitState.OPEN)
        self.assertTrue(state.is_open)
        self.assertEqual(state.total_requests, 3)
        self.assertEqual(state.retry_requests, 2)
        self.assertAlmostEqual(state.retry_ratio, 2 / 3)

    def test_closed_when_ratio_equals_budget(self) -> None:
        attempts = [att(ts=1, retry=True), att(ts=2)]
        (state,) = evaluate_retry_budget([budget(ratio=0.5)], attempts, 5)
        self.assertEqual(state.state, CircuitState.CLOSED)

    def test_min_requests_gates_opening(self) -> None:
        attempts = [att(ts=1, retry=True), att(ts=2, retry=True)]
        (state,) = evaluate_retry_budget([budget(ratio=0.5, min_requests=3)], attempts, 5)
        self.assertEqual(state.state, CircuitState.CLOSED)
        self.assertEqual(state.total_requests, 2)
        (state,) = evaluate_retry_budget([budget(ratio=0.5, min_requests=2)], attempts, 5)
        self.assertEqual(state.state, CircuitState.OPEN)

    def test_states_sorted_by_service_name(self) -> None:
        budgets = [budget("zeta"), budget("alpha"), budget("mid")]
        states = evaluate_retry_budget(budgets, [], 0)
        self.assertEqual([s.service for s in states], ["alpha", "mid", "zeta"])

    def test_ordering_of_inputs_does_not_change_result(self) -> None:
        budgets = [budget("a", ratio=0.1), budget("b", ratio=0.9)]
        attempts = [att("a", 1, True), att("b", 2), att("a", 3), att("b", 4, True)]
        forward = evaluate_retry_budget(budgets, attempts, 5)
        backward = evaluate_retry_budget(list(reversed(budgets)), list(reversed(attempts)), 5)
        self.assertEqual(forward, backward)

    def test_is_deterministic_across_calls(self) -> None:
        budgets = [budget()]
        attempts = [att(ts=1, retry=True)]
        self.assertEqual(
            evaluate_retry_budget(budgets, attempts, 4),
            evaluate_retry_budget(budgets, attempts, 4),
        )

    def test_returns_budget_state_records(self) -> None:
        (state,) = evaluate_retry_budget([budget(window=4)], [att(ts=3)], 5)
        self.assertIsInstance(state, BudgetState)
        self.assertEqual(state.window_start, 1.0)
        self.assertEqual(state.now, 5.0)
        self.assertEqual(state.max_retry_ratio, 0.5)


class TestWindowBoundaries(unittest.TestCase):
    def test_attempt_exactly_at_window_start_is_excluded(self) -> None:
        # window is (now - 10, now] = (0, 10]; ts=0 is outside.
        attempts = [att(ts=0, retry=True), att(ts=5)]
        (state,) = evaluate_retry_budget([budget(window=10)], attempts, 10)
        self.assertEqual(state.total_requests, 1)
        self.assertEqual(state.retry_requests, 0)

    def test_attempt_at_now_is_included(self) -> None:
        (state,) = evaluate_retry_budget([budget(window=10)], [att(ts=10)], 10)
        self.assertEqual(state.total_requests, 1)

    def test_old_retries_expire_and_close_circuit(self) -> None:
        attempts = [att(ts=1, retry=True), att(ts=2, retry=True)]
        (open_state,) = evaluate_retry_budget([budget(window=5)], attempts, 3)
        self.assertEqual(open_state.state, CircuitState.OPEN)
        (closed_state,) = evaluate_retry_budget([budget(window=5)], attempts, 10)
        self.assertEqual(closed_state.state, CircuitState.CLOSED)
        self.assertEqual(closed_state.total_requests, 0)

    def test_float_timestamps_and_window(self) -> None:
        (state,) = evaluate_retry_budget(
            [budget(window=0.5)], [att(ts=0.75, retry=True)], 1.0
        )
        self.assertEqual(state.total_requests, 1)
        self.assertEqual(state.window_start, 0.5)

    def test_ratio_of_one_never_opens(self) -> None:
        attempts = [att(ts=1, retry=True), att(ts=2, retry=True)]
        (state,) = evaluate_retry_budget([budget(ratio=1)], attempts, 3)
        self.assertEqual(state.state, CircuitState.CLOSED)


class TestEvaluateIgnoredAndErrors(unittest.TestCase):
    def test_attempts_for_unbudgeted_service_are_ignored(self) -> None:
        (state,) = evaluate_retry_budget([budget("api")], [att("other", 1, True)], 2)
        self.assertEqual(state.total_requests, 0)
        self.assertEqual(state.state, CircuitState.CLOSED)

    def test_rejects_duplicate_budgets(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budget([budget("api"), budget("api", ratio=0.2)], [], 1)

    def test_rejects_non_list_containers(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budget("api", [], 1)
        with self.assertRaises(ValueError):
            evaluate_retry_budget([], None, 1)
        with self.assertRaises(ValueError):
            evaluate_retry_budget([], "abc", 1)

    def test_rejects_wrong_record_types(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budget([("api", 0.5, 10)], [], 1)
        with self.assertRaises(ValueError):
            evaluate_retry_budget([budget()], [("api", 1.0, True)], 1)
        with self.assertRaises(ValueError):
            evaluate_retry_budget([budget()], [None], 1)

    def test_rejects_bad_now(self) -> None:
        for now in (True, None, "5", float("nan"), float("inf"), 2**60):
            with self.subTest(now=now):
                with self.assertRaises(ValueError):
                    evaluate_retry_budget([budget()], [], now)

    def test_rejects_attempt_after_now(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budget([budget()], [att(ts=6)], 5)

    def test_huge_int_inputs_raise_value_error_not_overflow(self) -> None:
        huge = 10**400
        with self.assertRaises(ValueError):
            evaluate_retry_budget([budget()], [], huge)
        with self.assertRaises(ValueError):
            ServiceBudget(service="api", max_retry_ratio=huge, window_seconds=1.0)
        with self.assertRaises(ValueError):
            Attempt(service="api", timestamp=huge, is_retry=False)

    def test_error_messages_do_not_echo_values(self) -> None:
        secret = "svc-" + "x" * 8
        with self.assertRaises(ValueError) as ctx:
            Attempt(service=secret + "\x00", timestamp=float("nan"), is_retry=False)
        self.assertNotIn(secret, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
