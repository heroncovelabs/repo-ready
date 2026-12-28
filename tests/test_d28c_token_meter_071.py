import dataclasses
import unittest

from repo_ready.d28c_token_meter_071 import (
    ModelUsage,
    UsageRecord,
    UsageSummary,
    aggregate_usage,
)


def rec(model="m", inp=10, out=5, cached=0, cost=None) -> UsageRecord:
    return UsageRecord(
        model=model,
        input_tokens=inp,
        output_tokens=out,
        cached_input_tokens=cached,
        cost_microdollars=cost,
    )


class TestHappyPath(unittest.TestCase):
    def test_totals_and_exact_microdollar_sum(self) -> None:
        summary = aggregate_usage(
            [
                rec("a", 100, 50, 20, 1_000_001),
                rec("a", 200, 10, 0, 2_000_002),
                rec("b", 5, 5, 5, 3),
            ]
        )
        self.assertIsInstance(summary, UsageSummary)
        self.assertEqual(summary.total.requests, 3)
        self.assertEqual(summary.total.input_tokens, 305)
        self.assertEqual(summary.total.output_tokens, 65)
        self.assertEqual(summary.total.cached_input_tokens, 25)
        self.assertEqual(summary.total.known_cost_microdollars, 3_000_006)
        self.assertIsInstance(summary.total.known_cost_microdollars, int)
        self.assertEqual(summary.total.unknown_cost_requests, 0)
        self.assertTrue(summary.total.cost_complete)

    def test_per_model_breakdown(self) -> None:
        summary = aggregate_usage(
            [rec("a", 100, 50, 20, 7), rec("b", 4, 1, 0, 9), rec("a", 100, 0, 0, 1)]
        )
        a, b = summary.models
        self.assertEqual((a.model, a.requests, a.input_tokens), ("a", 2, 200))
        self.assertEqual(a.known_cost_microdollars, 8)
        self.assertEqual((b.model, b.requests, b.known_cost_microdollars), ("b", 1, 9))
        self.assertIsNone(summary.total.model)

    def test_cache_hit_ratio(self) -> None:
        summary = aggregate_usage([rec("a", 100, 0, 25), rec("b", 300, 0, 75)])
        self.assertEqual(summary.total.cache_hit_ratio, 0.25)
        self.assertEqual(summary.models[0].cache_hit_ratio, 0.25)

    def test_cache_hit_ratio_full_hit(self) -> None:
        summary = aggregate_usage([rec("a", 8, 0, 8)])
        self.assertEqual(summary.total.cache_hit_ratio, 1.0)

    def test_record_is_frozen(self) -> None:
        r = rec()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.input_tokens = 1  # type: ignore[misc]


class TestEmptyAndBoundary(unittest.TestCase):
    def test_empty_iterable(self) -> None:
        summary = aggregate_usage([])
        self.assertEqual(summary.models, ())
        self.assertEqual(summary.total.requests, 0)
        self.assertEqual(summary.total.known_cost_microdollars, 0)
        self.assertIsNone(summary.total.cache_hit_ratio)
        self.assertTrue(summary.total.cost_complete)

    def test_generator_input(self) -> None:
        summary = aggregate_usage(rec(inp=i) for i in range(1, 4))
        self.assertEqual(summary.total.input_tokens, 6)

    def test_zero_tokens_has_no_ratio(self) -> None:
        summary = aggregate_usage([rec(inp=0, out=0, cached=0, cost=0)])
        self.assertIsNone(summary.total.cache_hit_ratio)
        self.assertEqual(summary.total.known_cost_microdollars, 0)
        self.assertEqual(summary.total.requests, 1)

    def test_zero_cache_ratio(self) -> None:
        summary = aggregate_usage([rec(inp=10, cached=0)])
        self.assertEqual(summary.total.cache_hit_ratio, 0.0)

    def test_cached_equal_to_input_is_allowed(self) -> None:
        r = rec(inp=7, cached=7)
        self.assertEqual(r.cached_input_tokens, 7)

    def test_large_integers_stay_exact(self) -> None:
        big = 10**30
        summary = aggregate_usage(
            [rec("a", big, big, big, big), rec("a", 1, 1, 0, 1)]
        )
        self.assertEqual(summary.total.known_cost_microdollars, big + 1)
        self.assertEqual(summary.total.input_tokens, big + 1)
        self.assertEqual(summary.total.cache_hit_ratio, big / (big + 1))


class TestUnknownCostIsolation(unittest.TestCase):
    def test_unknown_cost_excluded_from_cost_total(self) -> None:
        summary = aggregate_usage([rec("a", 10, 10, 0, 500), rec("a", 10, 10, 0, None)])
        self.assertEqual(summary.total.known_cost_microdollars, 500)
        self.assertEqual(summary.total.unknown_cost_requests, 1)
        self.assertFalse(summary.total.cost_complete)

    def test_unknown_cost_still_counts_tokens_and_requests(self) -> None:
        summary = aggregate_usage([rec("a", 10, 4, 3, None)])
        self.assertEqual(summary.total.requests, 1)
        self.assertEqual(summary.total.input_tokens, 10)
        self.assertEqual(summary.total.output_tokens, 4)
        self.assertEqual(summary.total.cached_input_tokens, 3)
        self.assertEqual(summary.total.known_cost_microdollars, 0)

    def test_unknown_cost_isolated_per_model(self) -> None:
        summary = aggregate_usage([rec("a", cost=None), rec("b", cost=42)])
        a, b = summary.models
        self.assertEqual((a.unknown_cost_requests, a.known_cost_microdollars), (1, 0))
        self.assertFalse(a.cost_complete)
        self.assertEqual((b.unknown_cost_requests, b.known_cost_microdollars), (0, 42))
        self.assertTrue(b.cost_complete)

    def test_all_unknown_costs(self) -> None:
        summary = aggregate_usage([rec(cost=None), rec(cost=None)])
        self.assertEqual(summary.total.unknown_cost_requests, 2)
        self.assertEqual(summary.total.known_cost_microdollars, 0)

    def test_zero_cost_is_known(self) -> None:
        summary = aggregate_usage([rec(cost=0)])
        self.assertEqual(summary.total.unknown_cost_requests, 0)
        self.assertTrue(summary.total.cost_complete)


class TestDeterminism(unittest.TestCase):
    def test_model_order_is_sorted(self) -> None:
        summary = aggregate_usage([rec("zeta"), rec("alpha"), rec("Mid")])
        self.assertEqual([m.model for m in summary.models], ["Mid", "alpha", "zeta"])

    def test_record_order_does_not_change_result(self) -> None:
        records = [rec("b", 3, 1, 1, 5), rec("a", 7, 2, 0, None), rec("b", 1, 1, 0, 2)]
        forward = aggregate_usage(records)
        backward = aggregate_usage(list(reversed(records)))
        self.assertEqual(forward, backward)

    def test_repeated_calls_equal(self) -> None:
        records = [rec("a", 1, 1, 0, 1), rec("b", 2, 2, 1, None)]
        self.assertEqual(aggregate_usage(records), aggregate_usage(records))

    def test_models_are_model_usage_instances(self) -> None:
        summary = aggregate_usage([rec("a")])
        self.assertIsInstance(summary.models, tuple)
        self.assertIsInstance(summary.models[0], ModelUsage)


class TestRecordValidation(unittest.TestCase):
    def test_model_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            UsageRecord(model=None, input_tokens=1, output_tokens=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            UsageRecord(model=["a"], input_tokens=1, output_tokens=1)  # type: ignore[arg-type]

    def test_model_must_not_be_blank(self) -> None:
        with self.assertRaises(ValueError):
            UsageRecord(model="", input_tokens=1, output_tokens=1)
        with self.assertRaises(ValueError):
            UsageRecord(model="   ", input_tokens=1, output_tokens=1)

    def test_input_tokens_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            UsageRecord(model="a", input_tokens=1.0, output_tokens=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            UsageRecord(model="a", input_tokens="1", output_tokens=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            UsageRecord(model="a", input_tokens=None, output_tokens=1)  # type: ignore[arg-type]

    def test_bool_is_rejected_as_int(self) -> None:
        with self.assertRaises(TypeError):
            UsageRecord(model="a", input_tokens=True, output_tokens=1)
        with self.assertRaises(TypeError):
            UsageRecord(model="a", input_tokens=1, output_tokens=1, cost_microdollars=False)

    def test_output_tokens_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            UsageRecord(model="a", input_tokens=1, output_tokens=[1])  # type: ignore[arg-type]

    def test_cached_tokens_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            UsageRecord(model="a", input_tokens=1, output_tokens=1, cached_input_tokens=0.5)  # type: ignore[arg-type]

    def test_cost_must_be_int_or_none(self) -> None:
        with self.assertRaises(TypeError):
            UsageRecord(model="a", input_tokens=1, output_tokens=1, cost_microdollars=1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            UsageRecord(model="a", input_tokens=1, output_tokens=1, cost_microdollars="5")  # type: ignore[arg-type]

    def test_huge_float_cost_is_type_error_not_overflow(self) -> None:
        with self.assertRaises(TypeError):
            UsageRecord(model="a", input_tokens=1, output_tokens=1, cost_microdollars=1e308)  # type: ignore[arg-type]

    def test_huge_int_cost_is_kept_exact(self) -> None:
        r = rec(cost=10**400)
        self.assertEqual(aggregate_usage([r]).total.known_cost_microdollars, 10**400)

    def test_negative_values_rejected(self) -> None:
        with self.assertRaises(ValueError):
            UsageRecord(model="a", input_tokens=-1, output_tokens=0)
        with self.assertRaises(ValueError):
            UsageRecord(model="a", input_tokens=0, output_tokens=-1)
        with self.assertRaises(ValueError):
            UsageRecord(model="a", input_tokens=0, output_tokens=0, cached_input_tokens=-1)
        with self.assertRaises(ValueError):
            UsageRecord(model="a", input_tokens=0, output_tokens=0, cost_microdollars=-1)

    def test_cached_above_input_rejected(self) -> None:
        with self.assertRaises(ValueError):
            UsageRecord(model="a", input_tokens=5, output_tokens=0, cached_input_tokens=6)

    def test_missing_required_fields_rejected(self) -> None:
        with self.assertRaises(TypeError):
            UsageRecord(model="a")  # type: ignore[call-arg]


class TestAggregateValidation(unittest.TestCase):
    def test_none_records_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage(None)  # type: ignore[arg-type]

    def test_non_iterable_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage(42)  # type: ignore[arg-type]

    def test_string_and_mapping_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            aggregate_usage({"model": "a"})  # type: ignore[arg-type]

    def test_dict_record_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage([{"model": "a", "input_tokens": 1, "output_tokens": 1}])  # type: ignore[list-item]

    def test_list_record_rejected_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage([[1, 2, 3]])  # type: ignore[list-item]

    def test_none_record_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage([rec(), None])  # type: ignore[list-item]

    def test_bad_record_mid_stream_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage([rec("a"), "oops", rec("b")])  # type: ignore[list-item]

    def test_error_names_index(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            aggregate_usage([rec(), 3])  # type: ignore[list-item]
        self.assertIn("records[1]", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
