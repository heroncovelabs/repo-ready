import dataclasses
import unittest

from repo_ready.d30b_retry_budget_117 import (
    CircuitState,
    CircuitTransition,
    ErrorBudget,
    RetryRatio,
    RetryRecord,
    replay_circuit,
    validate_record,
    window_retry_ratio,
)


def budget(**overrides: object) -> ErrorBudget:
    values: dict = {
        "service": "api",
        "max_retry_ratio": 0.5,
        "window_seconds": 10,
        "min_requests": 2,
        "cooldown_seconds": 5,
    }
    values.update(overrides)
    return ErrorBudget(**values)


def rec(service: str, timestamp: object, is_retry: object = False) -> RetryRecord:
    return RetryRecord(service=service, timestamp=timestamp, is_retry=is_retry)


def raw(service: object = "api", timestamp: object = 1, is_retry: object = False) -> dict:
    return {"service": service, "timestamp": timestamp, "is_retry": is_retry}


class TestRetryRecord(unittest.TestCase):
    def test_valid_record_is_frozen(self) -> None:
        record = rec("api", 3, True)
        self.assertEqual((record.service, record.timestamp, record.is_retry), ("api", 3, True))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            record.timestamp = 4  # type: ignore[misc]

    def test_float_timestamp_accepted(self) -> None:
        self.assertEqual(rec("api", 1.5).timestamp, 1.5)

    def test_empty_service_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rec("", 1)

    def test_non_string_service_rejected(self) -> None:
        for value in (None, 1, ["api"], b"api"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    rec(value, 1)  # type: ignore[arg-type]

    def test_bool_timestamp_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rec("api", True)

    def test_string_timestamp_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rec("api", "1")

    def test_negative_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rec("api", -0.001)

    def test_non_finite_float_timestamp_rejected(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    rec("api", value)

    def test_huge_integer_timestamp_accepted_without_overflow(self) -> None:
        self.assertEqual(rec("api", 10**400).timestamp, 10**400)

    def test_non_bool_is_retry_rejected(self) -> None:
        for value in (1, 0, "yes", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    rec("api", 1, value)


class TestErrorBudget(unittest.TestCase):
    def test_valid_budget(self) -> None:
        b = budget()
        self.assertEqual(b.min_requests, 2)

    def test_ratio_bounds(self) -> None:
        self.assertEqual(budget(max_retry_ratio=1).max_retry_ratio, 1)
        self.assertEqual(budget(max_retry_ratio=0.01).max_retry_ratio, 0.01)
        for value in (0, 0.0, -0.1, 1.01, 2):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    budget(max_retry_ratio=value)

    def test_ratio_type_and_finiteness(self) -> None:
        with self.assertRaises(TypeError):
            budget(max_retry_ratio=True)
        with self.assertRaises(TypeError):
            budget(max_retry_ratio="0.5")
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=float("nan"))

    def test_window_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            budget(window_seconds=0)
        with self.assertRaises(ValueError):
            budget(window_seconds=-1)
        with self.assertRaises(TypeError):
            budget(window_seconds=None)
        with self.assertRaises(ValueError):
            budget(window_seconds=float("inf"))

    def test_min_requests_must_be_positive_int(self) -> None:
        with self.assertRaises(ValueError):
            budget(min_requests=0)
        for value in (1.0, True, "2", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    budget(min_requests=value)

    def test_cooldown_may_be_zero_but_not_negative(self) -> None:
        self.assertEqual(budget(cooldown_seconds=0).cooldown_seconds, 0)
        with self.assertRaises(ValueError):
            budget(cooldown_seconds=-1)
        with self.assertRaises(TypeError):
            budget(cooldown_seconds=False)

    def test_service_validated(self) -> None:
        with self.assertRaises(ValueError):
            budget(service="")
        with self.assertRaises(TypeError):
            budget(service=3)


class TestValidateRecord(unittest.TestCase):
    def test_mapping_converted(self) -> None:
        self.assertEqual(validate_record(raw("api", 2, True)), rec("api", 2, True))

    def test_record_instance_returned_unchanged(self) -> None:
        record = rec("api", 2)
        self.assertIs(validate_record(record), record)

    def test_non_mapping_rejected_with_type_error(self) -> None:
        for value in (None, ["api", 1, False], "api", 42):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    validate_record(value)

    def test_missing_key_rejected(self) -> None:
        record = raw()
        del record["is_retry"]
        with self.assertRaises(ValueError):
            validate_record(record)

    def test_extra_key_rejected(self) -> None:
        record = raw()
        record["extra"] = 1
        with self.assertRaises(ValueError):
            validate_record(record)

    def test_invalid_values_propagate(self) -> None:
        with self.assertRaises(TypeError):
            validate_record(raw(timestamp="1"))
        with self.assertRaises(ValueError):
            validate_record(raw(service=""))


class TestWindowRetryRatio(unittest.TestCase):
    def test_counts_only_matching_service(self) -> None:
        records = [rec("api", 1, True), rec("api", 2), rec("web", 3, True)]
        result = window_retry_ratio(records, budget(), 5)
        self.assertEqual(result, RetryRatio(service="api", requests=2, retries=1, ratio=0.5))

    def test_empty_records_give_zero_ratio(self) -> None:
        result = window_retry_ratio([], budget(), 5)
        self.assertEqual((result.requests, result.retries, result.ratio), (0, 0, 0.0))

    def test_window_start_is_exclusive(self) -> None:
        # window is (now - 10, now] = (0, 10]: timestamp 0 is outside, 10 is inside.
        records = [rec("api", 0, True), rec("api", 10, False)]
        result = window_retry_ratio(records, budget(), 10)
        self.assertEqual((result.requests, result.retries), (1, 0))

    def test_window_end_is_inclusive(self) -> None:
        result = window_retry_ratio([rec("api", 10, True)], budget(), 10)
        self.assertEqual((result.requests, result.retries), (1, 1))

    def test_records_after_now_ignored(self) -> None:
        records = [rec("api", 4), rec("api", 6, True)]
        result = window_retry_ratio(records, budget(), 5)
        self.assertEqual((result.requests, result.retries), (1, 0))

    def test_input_order_does_not_change_result(self) -> None:
        records = [rec("api", 3, True), rec("api", 1), rec("api", 2)]
        forward = window_retry_ratio(records, budget(), 5)
        backward = window_retry_ratio(list(reversed(records)), budget(), 5)
        self.assertEqual(forward, backward)

    def test_mapping_records_accepted(self) -> None:
        result = window_retry_ratio([raw("api", 1, True)], budget(), 2)
        self.assertEqual(result.retries, 1)

    def test_tuple_records_accepted(self) -> None:
        result = window_retry_ratio((rec("api", 1),), budget(), 2)
        self.assertEqual(result.requests, 1)

    def test_records_must_be_list_or_tuple(self) -> None:
        for value in (None, "abc", {"a": 1}, {rec("api", 1)}, iter([rec("api", 1)])):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    window_retry_ratio(value, budget(), 5)  # type: ignore[arg-type]

    def test_malformed_record_inside_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            window_retry_ratio([rec("api", 1), 7], budget(), 5)
        with self.assertRaises(ValueError):
            window_retry_ratio([raw(timestamp=-1)], budget(), 5)

    def test_record_with_invalid_field_rejected_even_if_outside_window(self) -> None:
        with self.assertRaises(ValueError):
            window_retry_ratio([raw("api", -5)], budget(), 100)

    def test_now_validated(self) -> None:
        with self.assertRaises(TypeError):
            window_retry_ratio([], budget(), "5")
        with self.assertRaises(ValueError):
            window_retry_ratio([], budget(), -1)

    def test_budget_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            window_retry_ratio([], {"service": "api"}, 5)  # type: ignore[arg-type]

    def test_huge_now_does_not_overflow(self) -> None:
        result = window_retry_ratio([rec("api", 10**400)], budget(), 10**400)
        self.assertEqual(result.requests, 1)


class TestReplayCircuit(unittest.TestCase):
    def test_no_records_no_transitions(self) -> None:
        self.assertEqual(replay_circuit([], budget()), ())

    def test_opens_when_ratio_exceeds_budget(self) -> None:
        records = [rec("api", 1), rec("api", 2, True), rec("api", 3, True)]
        # at t=2: 1/2 = 0.5, not above 0.5; at t=3: 2/3 > 0.5 -> open.
        transitions = replay_circuit(records, budget())
        self.assertEqual(
            transitions,
            (CircuitTransition("api", 3, CircuitState.CLOSED, CircuitState.OPEN),),
        )

    def test_ratio_equal_to_budget_does_not_open(self) -> None:
        records = [rec("api", 1), rec("api", 2, True)]
        self.assertEqual(replay_circuit(records, budget()), ())

    def test_min_requests_gate(self) -> None:
        records = [rec("api", 1, True)]
        self.assertEqual(replay_circuit(records, budget(min_requests=2)), ())
        self.assertEqual(
            replay_circuit(records, budget(min_requests=1)),
            (CircuitTransition("api", 1, CircuitState.CLOSED, CircuitState.OPEN),),
        )

    def test_closes_after_cooldown(self) -> None:
        records = [
            rec("api", 1, True),
            rec("api", 2, True),  # opens at 2
            rec("api", 6, False),  # 6 - 2 < 5: still open
            rec("api", 7, False),  # 7 - 2 >= 5: closes, then window 7 ratio is ok
        ]
        transitions = replay_circuit(records, budget())
        self.assertEqual(
            [(t.timestamp, t.from_state, t.to_state) for t in transitions],
            [
                (2, CircuitState.CLOSED, CircuitState.OPEN),
                (7, CircuitState.OPEN, CircuitState.CLOSED),
            ],
        )

    def test_reopens_after_cooldown_when_still_breaching(self) -> None:
        records = [rec("api", 1, True), rec("api", 2, True), rec("api", 7, True)]
        transitions = replay_circuit(records, budget(cooldown_seconds=5))
        self.assertEqual(
            [(t.timestamp, t.to_state) for t in transitions],
            [
                (2, CircuitState.OPEN),
                (7, CircuitState.CLOSED),
                (7, CircuitState.OPEN),
            ],
        )

    def test_zero_cooldown_closes_then_reopens_while_window_still_breaches(self) -> None:
        records = [rec("api", 1, True), rec("api", 2, True), rec("api", 3, False)]
        transitions = replay_circuit(records, budget(cooldown_seconds=0))
        self.assertEqual(
            [(t.timestamp, t.to_state) for t in transitions],
            [
                (2, CircuitState.OPEN),
                (3, CircuitState.CLOSED),
                (3, CircuitState.OPEN),
            ],
        )

    def test_circuit_closes_once_window_clears(self) -> None:
        # window (1, 3] holds 2T and 3F: ratio 0.5 is not above 0.5.
        records = [rec("api", 1, True), rec("api", 2, True), rec("api", 3, False)]
        transitions = replay_circuit(records, budget(window_seconds=2, cooldown_seconds=0))
        self.assertEqual(
            [(t.timestamp, t.to_state) for t in transitions],
            [(2, CircuitState.OPEN), (3, CircuitState.CLOSED)],
        )

    def test_unsorted_input_replayed_in_timestamp_order(self) -> None:
        ordered = [rec("api", 1), rec("api", 2, True), rec("api", 3, True)]
        shuffled = [ordered[2], ordered[0], ordered[1]]
        self.assertEqual(replay_circuit(shuffled, budget()), replay_circuit(ordered, budget()))

    def test_equal_timestamps_keep_input_order(self) -> None:
        records = [rec("api", 1, True), rec("api", 1, False)]
        # Both at t=1, min_requests=2: after the first record (1 request) nothing
        # happens; after the second the ratio is 0.5, which does not open.
        self.assertEqual(replay_circuit(records, budget()), ())

    def test_other_services_ignored(self) -> None:
        records = [rec("web", 1, True), rec("web", 2, True), rec("api", 3)]
        self.assertEqual(replay_circuit(records, budget()), ())

    def test_transitions_are_deterministic(self) -> None:
        records = [rec("api", t, t % 2 == 0) for t in range(1, 20)]
        self.assertEqual(replay_circuit(records, budget()), replay_circuit(records, budget()))

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(TypeError):
            replay_circuit(None, budget())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            replay_circuit([], "api")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            replay_circuit([object()], budget())

    def test_transitions_alternate(self) -> None:
        records = [rec("api", t, t < 6) for t in range(1, 15)]
        states = [t.to_state for t in replay_circuit(records, budget())]
        for previous, current in zip(states, states[1:]):
            self.assertNotEqual(previous, current)


if __name__ == "__main__":
    unittest.main()
