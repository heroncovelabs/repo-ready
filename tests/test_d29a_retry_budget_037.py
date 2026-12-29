import unittest

from repo_ready.d29a_retry_budget_037 import (
    AttemptRecord,
    CircuitDecision,
    CircuitState,
    RetryBudgetConfig,
    evaluate_circuit,
    order_records,
    window_stats,
)

CFG = RetryBudgetConfig(
    window_ms=1000,
    max_retry_ratio=0.5,
    error_budget_ratio=0.5,
    min_attempts=2,
    open_duration_ms=500,
)


def rec(ts, retry=False, error=False):
    return AttemptRecord(timestamp_ms=ts, is_retry=retry, is_error=error)


class TestAttemptRecord(unittest.TestCase):
    def test_valid_record(self):
        r = rec(0)
        self.assertEqual((r.timestamp_ms, r.is_retry, r.is_error), (0, False, False))

    def test_rejects_bad_timestamp(self):
        for value in (-1, 1.0, "1", None, True):
            with self.subTest(value=value):
                with self.assertRaises((TypeError, ValueError)):
                    rec(value)

    def test_rejects_non_bool_flags(self):
        with self.assertRaises(TypeError):
            AttemptRecord(1, 1, False)
        with self.assertRaises(TypeError):
            AttemptRecord(1, False, None)

    def test_rejects_huge_timestamp_without_overflow(self):
        self.assertEqual(rec(10**400).timestamp_ms, 10**400)


class TestRetryBudgetConfig(unittest.TestCase):
    def test_valid_config(self):
        self.assertEqual(CFG.window_ms, 1000)

    def test_rejects_bad_window(self):
        for value in (0, -5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    RetryBudgetConfig(value, 0.5, 0.5)
        with self.assertRaises(TypeError):
            RetryBudgetConfig(1.0, 0.5, 0.5)
        with self.assertRaises(TypeError):
            RetryBudgetConfig(True, 0.5, 0.5)

    def test_rejects_ratio_out_of_range(self):
        for value in (-0.1, 1.5, 10**400):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    RetryBudgetConfig(10, value, 0.5)
                with self.assertRaises(ValueError):
                    RetryBudgetConfig(10, 0.5, value)

    def test_rejects_nan_ratio(self):
        with self.assertRaises(ValueError):
            RetryBudgetConfig(10, float("nan"), 0.5)

    def test_rejects_non_number_ratio(self):
        for value in ("0.5", None, True, [0.5]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    RetryBudgetConfig(10, value, 0.5)

    def test_accepts_integer_ratio_bounds(self):
        RetryBudgetConfig(10, 0, 1)

    def test_rejects_bad_min_attempts_and_open_duration(self):
        with self.assertRaises(ValueError):
            RetryBudgetConfig(10, 0.5, 0.5, min_attempts=0)
        with self.assertRaises(TypeError):
            RetryBudgetConfig(10, 0.5, 0.5, min_attempts=1.0)
        with self.assertRaises(ValueError):
            RetryBudgetConfig(10, 0.5, 0.5, open_duration_ms=-1)
        with self.assertRaises(TypeError):
            RetryBudgetConfig(10, 0.5, 0.5, open_duration_ms="1")


class TestOrderRecords(unittest.TestCase):
    def test_sorts_by_timestamp_stably(self):
        a, b, c = rec(5), rec(1, retry=True), rec(5, error=True)
        self.assertEqual(order_records([a, b, c]), (b, a, c))

    def test_empty_input(self):
        self.assertEqual(order_records([]), ())
        self.assertEqual(order_records(()), ())

    def test_rejects_non_sequence(self):
        for value in (None, "abc", {rec(1)}, 5):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    order_records(value)

    def test_rejects_malformed_element(self):
        with self.assertRaises(TypeError):
            order_records([rec(1), [1, 2, 3]])
        with self.assertRaises(TypeError):
            order_records([{"timestamp_ms": 1}])


class TestWindowStats(unittest.TestCase):
    def test_empty_window_has_no_ratios(self):
        s = window_stats([], 100, CFG)
        self.assertEqual((s.attempts, s.retries, s.errors), (0, 0, 0))
        self.assertIsNone(s.retry_ratio)
        self.assertIsNone(s.error_ratio)
        self.assertFalse(s.breached)

    def test_counts_and_ratios(self):
        records = [rec(10), rec(20, retry=True), rec(30, error=True), rec(40, True, True)]
        s = window_stats(records, 100, CFG)
        self.assertEqual((s.attempts, s.retries, s.errors), (4, 2, 2))
        self.assertEqual(s.retry_ratio, 0.5)
        self.assertEqual(s.error_ratio, 0.5)
        self.assertFalse(s.breached)

    def test_window_start_is_exclusive(self):
        # window (0, 1000] when now=1000: ts=0 is outside, ts=1 is inside.
        s = window_stats([rec(0), rec(1)], 1000, CFG)
        self.assertEqual(s.attempts, 1)
        self.assertEqual(s.window_start_ms, 0)
        self.assertEqual(s.window_end_ms, 1000)

    def test_record_at_now_is_included(self):
        self.assertEqual(window_stats([rec(100)], 100, CFG).attempts, 1)

    def test_old_records_are_ignored(self):
        s = window_stats([rec(1, error=True), rec(2, error=True)], 5000, CFG)
        self.assertEqual(s.attempts, 0)

    def test_retry_ratio_breach(self):
        records = [rec(1, retry=True), rec(2, retry=True), rec(3)]
        s = window_stats(records, 10, CFG)
        self.assertTrue(s.breached)

    def test_error_ratio_breach(self):
        records = [rec(1, error=True), rec(2, error=True), rec(3)]
        s = window_stats(records, 10, CFG)
        self.assertTrue(s.breached)

    def test_ratio_equal_to_limit_is_not_breach(self):
        records = [rec(1, retry=True), rec(2)]
        self.assertFalse(window_stats(records, 10, CFG).breached)

    def test_min_attempts_suppresses_breach(self):
        s = window_stats([rec(1, error=True)], 10, CFG)
        self.assertEqual(s.error_ratio, 1.0)
        self.assertFalse(s.breached)

    def test_future_record_rejected(self):
        with self.assertRaises(ValueError):
            window_stats([rec(101)], 100, CFG)

    def test_rejects_bad_now(self):
        for value in (-1, 1.0, "1", True, None):
            with self.subTest(value=value):
                with self.assertRaises((TypeError, ValueError)):
                    window_stats([], value, CFG)

    def test_rejects_bad_config_and_records(self):
        with self.assertRaises(TypeError):
            window_stats([], 1, {"window_ms": 1})
        with self.assertRaises(TypeError):
            window_stats(None, 1, CFG)
        with self.assertRaises(TypeError):
            window_stats(["x"], 1, CFG)

    def test_huge_now_does_not_overflow(self):
        s = window_stats([rec(10**400)], 10**400, CFG)
        self.assertEqual(s.attempts, 1)


class TestEvaluateCircuit(unittest.TestCase):
    def test_first_evaluation_healthy_is_closed(self):
        d = evaluate_circuit([rec(1)], 10, CFG)
        self.assertEqual(d.state, CircuitState.CLOSED)
        self.assertIsNone(d.opened_at_ms)
        self.assertEqual(d.reason, "healthy")

    def test_breach_opens_circuit(self):
        records = [rec(1, error=True), rec(2, error=True)]
        d = evaluate_circuit(records, 10, CFG)
        self.assertEqual(d.state, CircuitState.OPEN)
        self.assertEqual(d.opened_at_ms, 10)
        self.assertEqual(d.reason, "budget breached")

    def test_open_stays_open_during_cooldown(self):
        records = [rec(1, error=True), rec(2, error=True)]
        opened = evaluate_circuit(records, 10, CFG)
        d = evaluate_circuit([], 509, CFG, previous=opened)
        self.assertEqual(d.state, CircuitState.OPEN)
        self.assertEqual(d.opened_at_ms, 10)

    def test_cooldown_elapsed_moves_to_half_open(self):
        opened = evaluate_circuit([rec(1, error=True), rec(2, error=True)], 10, CFG)
        d = evaluate_circuit([], 510, CFG, previous=opened)
        self.assertEqual(d.state, CircuitState.HALF_OPEN)
        self.assertEqual(d.opened_at_ms, 10)
        self.assertEqual(d.reason, "cooldown elapsed")

    def test_half_open_healthy_probe_closes(self):
        half = CircuitDecision(CircuitState.HALF_OPEN, 600, 10, window_stats([], 600, CFG), "x")
        d = evaluate_circuit([rec(700)], 800, CFG, previous=half)
        self.assertEqual(d.state, CircuitState.CLOSED)
        self.assertIsNone(d.opened_at_ms)

    def test_half_open_breached_probe_reopens(self):
        half = CircuitDecision(CircuitState.HALF_OPEN, 600, 10, window_stats([], 600, CFG), "x")
        records = [rec(700, error=True), rec(710, error=True)]
        d = evaluate_circuit(records, 800, CFG, previous=half)
        self.assertEqual(d.state, CircuitState.OPEN)
        self.assertEqual(d.opened_at_ms, 800)
        self.assertEqual(d.reason, "probe breached budget")

    def test_closed_with_zero_open_duration_half_opens_immediately(self):
        cfg = RetryBudgetConfig(1000, 0.5, 0.5, min_attempts=1, open_duration_ms=0)
        opened = evaluate_circuit([rec(1, error=True)], 10, cfg)
        self.assertEqual(opened.state, CircuitState.OPEN)
        d = evaluate_circuit([rec(1, error=True)], 10, cfg, previous=opened)
        self.assertEqual(d.state, CircuitState.HALF_OPEN)

    def test_deterministic_repeat(self):
        records = [rec(3, retry=True), rec(1), rec(2, error=True)]
        self.assertEqual(
            evaluate_circuit(records, 50, CFG),
            evaluate_circuit(list(reversed(records)), 50, CFG),
        )

    def test_rejects_wrong_previous_type(self):
        with self.assertRaises(TypeError):
            evaluate_circuit([], 10, CFG, previous="open")

    def test_rejects_previous_after_now(self):
        prev = evaluate_circuit([], 50, CFG)
        with self.assertRaises(ValueError):
            evaluate_circuit([], 10, CFG, previous=prev)

    def test_rejects_bad_records_and_config(self):
        with self.assertRaises(TypeError):
            evaluate_circuit(None, 10, CFG)
        with self.assertRaises(TypeError):
            evaluate_circuit([], 10, None)


if __name__ == "__main__":
    unittest.main()
