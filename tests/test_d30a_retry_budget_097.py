import unittest

from repo_ready.d30a_retry_budget_097 import (
    CircuitSnapshot,
    CircuitState,
    RetryRecord,
    ServiceBudget,
    WindowStats,
    evaluate_circuit,
    sort_records,
    window_stats,
)


def rec(ts, service="api", is_retry=False):
    return RetryRecord(timestamp=ts, service=service, is_retry=is_retry)


def budget(**kw):
    params = {"service": "api", "retry_budget": 0.5, "window_seconds": 10}
    params.update(kw)
    return ServiceBudget(**params)


class TestServiceBudgetValidation(unittest.TestCase):
    def test_valid_budget_accepted(self):
        b = budget(min_requests=3, cooldown_seconds=5)
        self.assertEqual(b.retry_budget, 0.5)
        self.assertEqual(b.min_requests, 3)
        self.assertEqual(b.cooldown_seconds, 5)

    def test_int_ratio_is_normalised_to_float(self):
        self.assertIsInstance(budget(retry_budget=1).retry_budget, float)

    def test_ratio_boundaries_accepted(self):
        budget(retry_budget=0)
        budget(retry_budget=1)
        budget(retry_budget=0.0)
        budget(retry_budget=1.0)

    def test_ratio_out_of_range_rejected(self):
        for value in (-0.01, 1.01, float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                budget(retry_budget=value)

    def test_huge_int_ratio_rejected_as_value_error(self):
        with self.assertRaises(ValueError):
            budget(retry_budget=10 ** 400)

    def test_ratio_wrong_type_rejected(self):
        for value in (True, "0.5", None, [0.5]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                budget(retry_budget=value)

    def test_empty_or_blank_service_rejected(self):
        for value in ("", "   "):
            with self.subTest(value=value), self.assertRaises(ValueError):
                budget(service=value)

    def test_non_str_service_rejected(self):
        for value in (None, 1, b"api", ["api"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                budget(service=value)

    def test_window_must_be_positive_int(self):
        with self.assertRaises(ValueError):
            budget(window_seconds=0)
        with self.assertRaises(TypeError):
            budget(window_seconds=10.0)
        with self.assertRaises(TypeError):
            budget(window_seconds=True)

    def test_min_requests_must_be_at_least_one(self):
        with self.assertRaises(ValueError):
            budget(min_requests=0)
        with self.assertRaises(TypeError):
            budget(min_requests="1")

    def test_cooldown_must_be_non_negative_int(self):
        budget(cooldown_seconds=0)
        with self.assertRaises(ValueError):
            budget(cooldown_seconds=-1)
        with self.assertRaises(TypeError):
            budget(cooldown_seconds=None)


class TestRetryRecordValidation(unittest.TestCase):
    def test_valid_record(self):
        r = rec(0)
        self.assertEqual((r.timestamp, r.service, r.is_retry), (0, "api", False))

    def test_negative_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            rec(-1)

    def test_timestamp_type_rejected(self):
        for value in (True, 1.5, "1", None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                rec(value)

    def test_is_retry_must_be_bool(self):
        for value in (0, 1, "yes", None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                RetryRecord(timestamp=0, service="api", is_retry=value)

    def test_service_validated(self):
        with self.assertRaises(ValueError):
            rec(0, service="")
        with self.assertRaises(TypeError):
            rec(0, service=5)


class TestWindowStats(unittest.TestCase):
    def test_empty_records_give_zero_ratio(self):
        s = window_stats([], budget(), now=5)
        self.assertEqual(s, WindowStats("api", 5, 0, 0, 0.0))

    def test_ratio_counts_retries_over_total(self):
        records = [rec(1), rec(2, is_retry=True), rec(3), rec(4, is_retry=True)]
        s = window_stats(records, budget(), now=5)
        self.assertEqual((s.total, s.retries), (4, 2))
        self.assertEqual(s.retry_ratio, 0.5)

    def test_window_is_half_open_on_left(self):
        # window_seconds=10, now=20 -> (10, 20]; ts=10 is excluded, ts=11 included
        records = [rec(10, is_retry=True), rec(11), rec(20)]
        s = window_stats(records, budget(window_seconds=10), now=20)
        self.assertEqual(s.total, 2)
        self.assertEqual(s.retries, 0)

    def test_record_at_now_is_included(self):
        s = window_stats([rec(20, is_retry=True)], budget(window_seconds=10), now=20)
        self.assertEqual((s.total, s.retries), (1, 1))

    def test_other_services_ignored(self):
        records = [rec(1, service="db", is_retry=True), rec(2)]
        s = window_stats(records, budget(), now=5)
        self.assertEqual((s.total, s.retries), (1, 0))

    def test_future_record_rejected(self):
        with self.assertRaises(ValueError):
            window_stats([rec(6)], budget(), now=5)

    def test_future_record_of_other_service_still_rejected(self):
        with self.assertRaises(ValueError):
            window_stats([rec(6, service="db")], budget(), now=5)

    def test_order_independent(self):
        records = [rec(3, is_retry=True), rec(1), rec(2)]
        a = window_stats(records, budget(), now=5)
        b = window_stats(list(reversed(records)), budget(), now=5)
        self.assertEqual(a, b)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(TypeError):
            window_stats(None, budget(), now=1)
        with self.assertRaises(TypeError):
            window_stats("abc", budget(), now=1)
        with self.assertRaises(TypeError):
            window_stats([("bad", 1)], budget(), now=1)
        with self.assertRaises(TypeError):
            window_stats([], "api", now=1)
        with self.assertRaises(TypeError):
            window_stats([], budget(), now=1.0)
        with self.assertRaises(ValueError):
            window_stats([], budget(), now=-1)

    def test_list_containing_list_is_type_error_not_crash(self):
        with self.assertRaises(TypeError):
            window_stats([[rec(1)]], budget(), now=5)


class TestSortRecords(unittest.TestCase):
    def test_canonical_order(self):
        records = [rec(2, "b"), rec(1, "b", True), rec(1, "a"), rec(1, "b", False)]
        out = sort_records(records)
        self.assertEqual(
            [(r.timestamp, r.service, r.is_retry) for r in out],
            [(1, "a", False), (1, "b", False), (1, "b", True), (2, "b", False)],
        )

    def test_empty_returns_empty_tuple(self):
        self.assertEqual(sort_records([]), ())

    def test_returns_tuple(self):
        self.assertIsInstance(sort_records([rec(1)]), tuple)

    def test_rejects_non_record(self):
        with self.assertRaises(TypeError):
            sort_records([rec(1), {"timestamp": 2}])

    def test_rejects_non_sequence(self):
        with self.assertRaises(TypeError):
            sort_records(rec(1))


class TestCircuitTransitions(unittest.TestCase):
    def test_fresh_circuit_closed_when_within_budget(self):
        snap = evaluate_circuit([rec(1), rec(2, is_retry=True)], budget(), now=5)
        self.assertEqual(snap.state, CircuitState.CLOSED)
        self.assertIsNone(snap.opened_at)
        self.assertEqual(snap.service, "api")
        self.assertEqual(snap.now, 5)

    def test_closed_opens_when_ratio_exceeds_budget(self):
        records = [rec(1, is_retry=True), rec(2, is_retry=True), rec(3)]
        snap = evaluate_circuit(records, budget(retry_budget=0.5), now=5)
        self.assertEqual(snap.state, CircuitState.OPEN)
        self.assertEqual(snap.opened_at, 5)

    def test_ratio_equal_to_budget_stays_closed(self):
        records = [rec(1, is_retry=True), rec(2)]
        snap = evaluate_circuit(records, budget(retry_budget=0.5), now=5)
        self.assertEqual(snap.state, CircuitState.CLOSED)

    def test_min_requests_gate_prevents_opening(self):
        records = [rec(1, is_retry=True)]
        snap = evaluate_circuit(records, budget(min_requests=2), now=5)
        self.assertEqual(snap.state, CircuitState.CLOSED)

    def test_min_requests_met_allows_opening(self):
        records = [rec(1, is_retry=True), rec(2, is_retry=True)]
        snap = evaluate_circuit(records, budget(min_requests=2), now=5)
        self.assertEqual(snap.state, CircuitState.OPEN)

    def test_open_stays_open_during_cooldown(self):
        b = budget(cooldown_seconds=10)
        first = evaluate_circuit([rec(1, is_retry=True)], b, now=5)
        self.assertEqual(first.state, CircuitState.OPEN)
        second = evaluate_circuit([rec(1, is_retry=True)], b, now=14, previous=first)
        self.assertEqual(second.state, CircuitState.OPEN)
        self.assertEqual(second.opened_at, 5)

    def test_open_moves_to_half_open_at_cooldown_boundary(self):
        b = budget(cooldown_seconds=10)
        first = evaluate_circuit([rec(1, is_retry=True)], b, now=5)
        second = evaluate_circuit([], b, now=15, previous=first)
        self.assertEqual(second.state, CircuitState.HALF_OPEN)
        self.assertEqual(second.opened_at, 5)

    def test_half_open_closes_when_within_budget(self):
        b = budget(cooldown_seconds=0, window_seconds=10)
        first = evaluate_circuit([rec(1, is_retry=True)], b, now=5)
        half = evaluate_circuit([], b, now=6, previous=first)
        self.assertEqual(half.state, CircuitState.HALF_OPEN)
        closed = evaluate_circuit([rec(7)], b, now=7, previous=half)
        self.assertEqual(closed.state, CircuitState.CLOSED)
        self.assertIsNone(closed.opened_at)

    def test_half_open_reopens_when_still_over_budget(self):
        b = budget(cooldown_seconds=0, window_seconds=10)
        first = evaluate_circuit([rec(1, is_retry=True)], b, now=5)
        half = evaluate_circuit([], b, now=6, previous=first)
        reopened = evaluate_circuit([rec(7, is_retry=True)], b, now=7, previous=half)
        self.assertEqual(reopened.state, CircuitState.OPEN)
        self.assertEqual(reopened.opened_at, 7)

    def test_previous_must_match_service(self):
        first = evaluate_circuit([], budget(service="db"), now=1)
        with self.assertRaises(ValueError):
            evaluate_circuit([], budget(), now=2, previous=first)

    def test_previous_must_be_snapshot(self):
        with self.assertRaises(TypeError):
            evaluate_circuit([], budget(), now=2, previous="closed")

    def test_time_must_not_go_backwards(self):
        first = evaluate_circuit([], budget(), now=5)
        with self.assertRaises(ValueError):
            evaluate_circuit([], budget(), now=4, previous=first)

    def test_budget_type_checked(self):
        with self.assertRaises(TypeError):
            evaluate_circuit([], {"service": "api"}, now=1)

    def test_snapshot_carries_stats(self):
        snap = evaluate_circuit([rec(1, is_retry=True), rec(2)], budget(), now=5)
        self.assertIsInstance(snap, CircuitSnapshot)
        self.assertEqual((snap.stats.total, snap.stats.retries), (2, 1))

    def test_order_independent_transitions(self):
        records = [rec(3, is_retry=True), rec(1, is_retry=True), rec(2)]
        a = evaluate_circuit(records, budget(), now=5)
        b = evaluate_circuit(list(reversed(records)), budget(), now=5)
        self.assertEqual(a, b)

    def test_deterministic_repeat(self):
        records = [rec(1, is_retry=True), rec(4)]
        self.assertEqual(
            evaluate_circuit(records, budget(), now=5),
            evaluate_circuit(records, budget(), now=5),
        )


if __name__ == "__main__":
    unittest.main()
