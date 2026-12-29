import dataclasses
import unittest

from repo_ready.d29a_retry_budget_067 import (
    CLOSED,
    HALF_OPEN,
    OPEN,
    STATES,
    BudgetStatus,
    CircuitTransition,
    RequestRecord,
    RetryBudgetTracker,
    ServiceBudget,
    evaluate_budget,
)

SVC = "payments"


def budget(**overrides: object) -> ServiceBudget:
    values: dict[str, object] = {
        "service": SVC,
        "max_retry_ratio": 0.5,
        "window_seconds": 10.0,
        "min_requests": 2,
        "cooldown_seconds": 5.0,
    }
    values.update(overrides)
    return ServiceBudget(**values)  # type: ignore[arg-type]


def rec(ts: float, attempts: int = 1, failed: bool = False, service: str = SVC) -> RequestRecord:
    return RequestRecord(service=service, timestamp=ts, attempts=attempts, failed=failed)


class TestServiceBudgetValidation(unittest.TestCase):
    def test_valid_budget_is_built(self) -> None:
        b = budget()
        self.assertEqual(b.service, SVC)
        self.assertEqual(b.min_requests, 2)

    def test_integer_ratio_and_window_are_accepted(self) -> None:
        b = budget(max_retry_ratio=1, window_seconds=3)
        self.assertEqual(b.max_retry_ratio, 1)

    def test_ratio_boundaries_are_inclusive(self) -> None:
        self.assertEqual(budget(max_retry_ratio=0.0).max_retry_ratio, 0.0)
        self.assertEqual(budget(max_retry_ratio=1.0).max_retry_ratio, 1.0)

    def test_ratio_above_one_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=1.01)

    def test_negative_ratio_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=-0.1)

    def test_nan_ratio_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=float("nan"))

    def test_bool_ratio_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(max_retry_ratio=True)

    def test_string_ratio_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(max_retry_ratio="0.5")

    def test_huge_int_ratio_raises_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=10**400)

    def test_zero_window_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(window_seconds=0)

    def test_negative_window_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(window_seconds=-1.0)

    def test_infinite_window_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(window_seconds=float("inf"))

    def test_window_wrong_type_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(window_seconds=[10])

    def test_min_requests_zero_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(min_requests=0)

    def test_min_requests_float_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(min_requests=2.0)

    def test_min_requests_bool_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(min_requests=True)

    def test_negative_cooldown_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(cooldown_seconds=-0.5)

    def test_zero_cooldown_is_accepted(self) -> None:
        self.assertEqual(budget(cooldown_seconds=0).cooldown_seconds, 0)

    def test_empty_service_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(service="   ")

    def test_non_string_service_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(service=["payments"])


class TestRequestRecordValidation(unittest.TestCase):
    def test_retries_is_attempts_minus_one(self) -> None:
        self.assertEqual(rec(1.0, attempts=3).retries, 2)
        self.assertEqual(rec(1.0).retries, 0)

    def test_zero_attempts_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rec(1.0, attempts=0)

    def test_bool_attempts_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rec(1.0, attempts=True)

    def test_non_bool_failed_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            RequestRecord(service=SVC, timestamp=1.0, attempts=1, failed=1)  # type: ignore[arg-type]

    def test_nan_timestamp_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rec(float("nan"))

    def test_huge_int_timestamp_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            rec(10**400)

    def test_bool_timestamp_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rec(True)  # type: ignore[arg-type]

    def test_empty_service_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rec(1.0, service="")

    def test_record_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rec(1.0).attempts = 5  # type: ignore[misc]


class TestEvaluateBudget(unittest.TestCase):
    def test_empty_records_give_zero_stats(self) -> None:
        status = evaluate_budget(budget(), [], 100.0)
        self.assertEqual(status.requests, 0)
        self.assertEqual(status.retries, 0)
        self.assertEqual(status.retry_ratio, 0.0)
        self.assertEqual(status.budget_remaining, 0.0)
        self.assertFalse(status.exhausted)

    def test_ratio_counts_retries_over_requests(self) -> None:
        records = [rec(1.0, attempts=3), rec(2.0), rec(3.0, attempts=2), rec(4.0)]
        status = evaluate_budget(budget(), records, 5.0)
        self.assertIsInstance(status, BudgetStatus)
        self.assertEqual(status.requests, 4)
        self.assertEqual(status.retries, 3)
        self.assertEqual(status.retry_ratio, 0.75)
        self.assertTrue(status.exhausted)

    def test_budget_remaining_is_allowance_minus_retries(self) -> None:
        records = [rec(1.0, attempts=2), rec(2.0), rec(3.0), rec(4.0)]
        status = evaluate_budget(budget(max_retry_ratio=0.5), records, 5.0)
        self.assertEqual(status.budget_remaining, 0.5 * 4 - 1)

    def test_ratio_equal_to_budget_is_not_exhausted(self) -> None:
        records = [rec(1.0, attempts=2), rec(2.0)]
        status = evaluate_budget(budget(max_retry_ratio=0.5), records, 3.0)
        self.assertEqual(status.retry_ratio, 0.5)
        self.assertFalse(status.exhausted)

    def test_below_min_requests_is_not_exhausted(self) -> None:
        status = evaluate_budget(budget(min_requests=3), [rec(1.0, attempts=5)], 2.0)
        self.assertEqual(status.retry_ratio, 4.0)
        self.assertFalse(status.exhausted)

    def test_window_start_is_exclusive_and_end_inclusive(self) -> None:
        records = [rec(0.0, attempts=2), rec(10.0), rec(5.0)]
        status = evaluate_budget(budget(window_seconds=10.0), records, 10.0)
        self.assertEqual(status.requests, 2)
        self.assertEqual(status.retries, 0)

    def test_records_are_order_independent(self) -> None:
        records = [rec(1.0, attempts=2), rec(2.0), rec(3.0, attempts=3)]
        forward = evaluate_budget(budget(), records, 4.0)
        backward = evaluate_budget(budget(), list(reversed(records)), 4.0)
        self.assertEqual(forward, backward)

    def test_accepts_tuple_and_generator(self) -> None:
        records = (rec(1.0, attempts=2), rec(2.0))
        self.assertEqual(
            evaluate_budget(budget(), records, 3.0).requests,
            evaluate_budget(budget(), iter(records), 3.0).requests,
        )

    def test_other_service_record_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_budget(budget(), [rec(1.0, service="search")], 2.0)

    def test_future_record_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_budget(budget(), [rec(5.0)], 4.0)

    def test_wrong_element_type_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_budget(budget(), [("payments", 1.0)], 2.0)  # type: ignore[list-item]

    def test_string_records_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_budget(budget(), "payments", 2.0)  # type: ignore[arg-type]

    def test_none_records_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_budget(budget(), None, 2.0)  # type: ignore[arg-type]

    def test_non_budget_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_budget({"service": SVC}, [], 2.0)  # type: ignore[arg-type]

    def test_nan_now_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_budget(budget(), [], float("nan"))

    def test_huge_int_now_is_rejected_as_value_error(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_budget(budget(), [], 10**400)

    def test_string_now_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_budget(budget(), [], "1.0")  # type: ignore[arg-type]


class TestRetryBudgetTracker(unittest.TestCase):
    def test_starts_closed_and_allows_requests(self) -> None:
        tracker = RetryBudgetTracker(budget())
        self.assertEqual(tracker.state, CLOSED)
        self.assertTrue(tracker.allow_request(0.0))
        self.assertEqual(tracker.transitions, ())

    def test_opens_when_ratio_exceeds_budget(self) -> None:
        tracker = RetryBudgetTracker(budget(max_retry_ratio=0.5, min_requests=2))
        self.assertEqual(tracker.record(rec(1.0, attempts=3)), ())
        emitted = tracker.record(rec(2.0, attempts=3))
        self.assertEqual(len(emitted), 1)
        self.assertEqual(
            emitted[0],
            CircuitTransition(SVC, 2.0, CLOSED, OPEN, 2.0),
        )
        self.assertEqual(tracker.state, OPEN)
        self.assertFalse(tracker.allow_request(2.5))

    def test_ratio_equal_to_budget_does_not_open(self) -> None:
        tracker = RetryBudgetTracker(budget(max_retry_ratio=0.5, min_requests=2))
        tracker.record(rec(1.0, attempts=2))
        tracker.record(rec(2.0))
        self.assertEqual(tracker.state, CLOSED)

    def test_min_requests_gates_opening(self) -> None:
        tracker = RetryBudgetTracker(budget(max_retry_ratio=0.0, min_requests=3))
        tracker.record(rec(1.0, attempts=2))
        tracker.record(rec(2.0, attempts=2))
        self.assertEqual(tracker.state, CLOSED)
        tracker.record(rec(3.0, attempts=2))
        self.assertEqual(tracker.state, OPEN)

    def test_old_retries_slide_out_of_window(self) -> None:
        tracker = RetryBudgetTracker(budget(max_retry_ratio=0.5, min_requests=2, window_seconds=10.0))
        tracker.record(rec(0.0, attempts=3))
        tracker.record(rec(20.0))
        tracker.record(rec(21.0))
        self.assertEqual(tracker.state, CLOSED)

    def test_cooldown_moves_open_to_half_open(self) -> None:
        tracker = RetryBudgetTracker(budget(cooldown_seconds=5.0))
        tracker.record(rec(1.0, attempts=3))
        tracker.record(rec(2.0, attempts=3))
        self.assertEqual(tracker.state_at(6.9), OPEN)
        self.assertEqual(tracker.state_at(7.0), HALF_OPEN)
        self.assertTrue(tracker.allow_request(7.0))
        self.assertEqual(tracker.state, OPEN)  # state_at does not mutate

    def test_half_open_probe_success_closes_and_clears_history(self) -> None:
        tracker = RetryBudgetTracker(budget(cooldown_seconds=5.0))
        tracker.record(rec(1.0, attempts=3))
        tracker.record(rec(2.0, attempts=3))
        emitted = tracker.record(rec(8.0))
        self.assertEqual(
            [(t.from_state, t.to_state) for t in emitted],
            [(OPEN, HALF_OPEN), (HALF_OPEN, CLOSED)],
        )
        self.assertEqual(tracker.state, CLOSED)
        # history was cleared, so one more clean request does not reopen
        tracker.record(rec(9.0))
        self.assertEqual(tracker.state, CLOSED)

    def test_half_open_probe_with_retry_reopens(self) -> None:
        tracker = RetryBudgetTracker(budget(cooldown_seconds=5.0))
        tracker.record(rec(1.0, attempts=3))
        tracker.record(rec(2.0, attempts=3))
        emitted = tracker.record(rec(8.0, attempts=2))
        self.assertEqual(
            [(t.from_state, t.to_state) for t in emitted],
            [(OPEN, HALF_OPEN), (HALF_OPEN, OPEN)],
        )
        self.assertEqual(tracker.state, OPEN)
        self.assertFalse(tracker.allow_request(8.5))
        self.assertEqual(tracker.state_at(13.0), HALF_OPEN)

    def test_half_open_failed_probe_reopens(self) -> None:
        tracker = RetryBudgetTracker(budget(cooldown_seconds=5.0))
        tracker.record(rec(1.0, attempts=3))
        tracker.record(rec(2.0, attempts=3))
        tracker.record(rec(8.0, failed=True))
        self.assertEqual(tracker.state, OPEN)

    def test_zero_cooldown_half_opens_immediately(self) -> None:
        tracker = RetryBudgetTracker(budget(cooldown_seconds=0.0))
        tracker.record(rec(1.0, attempts=3))
        tracker.record(rec(2.0, attempts=3))
        self.assertEqual(tracker.state_at(2.0), HALF_OPEN)

    def test_transitions_are_recorded_in_order(self) -> None:
        tracker = RetryBudgetTracker(budget(cooldown_seconds=1.0))
        tracker.record(rec(1.0, attempts=3))
        tracker.record(rec(2.0, attempts=3))
        tracker.record(rec(4.0))
        self.assertEqual(
            [(t.from_state, t.to_state) for t in tracker.transitions],
            [(CLOSED, OPEN), (OPEN, HALF_OPEN), (HALF_OPEN, CLOSED)],
        )
        self.assertIsInstance(tracker.transitions, tuple)

    def test_replay_is_deterministic(self) -> None:
        script = [rec(1.0, attempts=3), rec(2.0, attempts=3), rec(9.0), rec(10.0, attempts=4)]
        first = RetryBudgetTracker(budget(cooldown_seconds=3.0))
        second = RetryBudgetTracker(budget(cooldown_seconds=3.0))
        for r in script:
            first.record(r)
            second.record(r)
        self.assertEqual(first.transitions, second.transitions)
        self.assertEqual(first.state, second.state)

    def test_out_of_order_record_is_rejected(self) -> None:
        tracker = RetryBudgetTracker(budget())
        tracker.record(rec(5.0))
        with self.assertRaises(ValueError):
            tracker.record(rec(4.0))

    def test_equal_timestamps_are_accepted(self) -> None:
        tracker = RetryBudgetTracker(budget())
        tracker.record(rec(5.0))
        tracker.record(rec(5.0))

    def test_state_at_before_last_record_is_rejected(self) -> None:
        tracker = RetryBudgetTracker(budget())
        tracker.record(rec(5.0))
        with self.assertRaises(ValueError):
            tracker.state_at(4.0)

    def test_record_for_other_service_is_rejected(self) -> None:
        tracker = RetryBudgetTracker(budget())
        with self.assertRaises(ValueError):
            tracker.record(rec(1.0, service="search"))

    def test_non_record_is_rejected(self) -> None:
        tracker = RetryBudgetTracker(budget())
        with self.assertRaises(TypeError):
            tracker.record(("payments", 1.0))  # type: ignore[arg-type]

    def test_non_budget_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker(None)  # type: ignore[arg-type]

    def test_nan_now_is_rejected(self) -> None:
        tracker = RetryBudgetTracker(budget())
        with self.assertRaises(ValueError):
            tracker.state_at(float("nan"))

    def test_huge_int_now_is_rejected_as_value_error(self) -> None:
        tracker = RetryBudgetTracker(budget())
        with self.assertRaises(ValueError):
            tracker.allow_request(10**400)

    def test_states_constant_lists_all_states(self) -> None:
        self.assertEqual(STATES, (CLOSED, OPEN, HALF_OPEN))


if __name__ == "__main__":
    unittest.main()
