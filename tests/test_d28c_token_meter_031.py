import dataclasses
import unittest

from repo_ready.d28c_token_meter_031 import (
    ModelUsageSummary,
    TokenMeterError,
    TokenUsageRecord,
    TokenUsageReport,
    aggregate_token_usage,
    record_from_mapping,
)


def rec(model="m", inp=10, out=5, cached=0, cost=None):
    return TokenUsageRecord(
        model=model,
        input_tokens=inp,
        output_tokens=out,
        cached_input_tokens=cached,
        cost_microdollars=cost,
    )


class TestRecordValidation(unittest.TestCase):
    def test_valid_record_defaults(self):
        r = TokenUsageRecord(model="a", input_tokens=1, output_tokens=2)
        self.assertEqual(r.cached_input_tokens, 0)
        self.assertIsNone(r.cost_microdollars)

    def test_record_is_frozen(self):
        r = rec()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.model = "other"  # type: ignore[misc]

    def test_model_must_be_str(self):
        with self.assertRaises(TypeError):
            rec(model=1)

    def test_model_must_not_be_none(self):
        with self.assertRaises(TypeError):
            rec(model=None)

    def test_model_must_not_be_empty(self):
        with self.assertRaises(TokenMeterError):
            rec(model="")

    def test_model_must_not_be_blank(self):
        with self.assertRaises(TokenMeterError):
            rec(model="   ")

    def test_input_tokens_must_be_int(self):
        with self.assertRaises(TypeError):
            rec(inp=1.0)

    def test_input_tokens_reject_bool(self):
        with self.assertRaises(TypeError):
            rec(inp=True)

    def test_input_tokens_reject_str(self):
        with self.assertRaises(TypeError):
            rec(inp="10")

    def test_output_tokens_must_be_int(self):
        with self.assertRaises(TypeError):
            rec(out=None)

    def test_output_tokens_reject_bool(self):
        with self.assertRaises(TypeError):
            rec(out=False)

    def test_cached_tokens_must_be_int(self):
        with self.assertRaises(TypeError):
            rec(cached=[1])

    def test_cost_must_be_int_or_none(self):
        with self.assertRaises(TypeError):
            rec(cost=1.5)

    def test_cost_rejects_bool(self):
        with self.assertRaises(TypeError):
            rec(cost=True)

    def test_cost_rejects_str(self):
        with self.assertRaises(TypeError):
            rec(cost="5")

    def test_negative_input_rejected(self):
        with self.assertRaises(TokenMeterError):
            rec(inp=-1)

    def test_negative_output_rejected(self):
        with self.assertRaises(TokenMeterError):
            rec(out=-1)

    def test_negative_cached_rejected(self):
        with self.assertRaises(TokenMeterError):
            rec(cached=-1)

    def test_negative_cost_rejected(self):
        with self.assertRaises(TokenMeterError):
            rec(cost=-1)

    def test_cached_cannot_exceed_input(self):
        with self.assertRaises(TokenMeterError):
            rec(inp=5, cached=6)

    def test_boundary_zero_values_accepted(self):
        r = rec(inp=0, out=0, cached=0, cost=0)
        self.assertEqual(r.cost_microdollars, 0)

    def test_cached_equal_to_input_accepted(self):
        r = rec(inp=7, cached=7)
        self.assertEqual(r.cached_input_tokens, 7)

    def test_large_integers_stay_exact(self):
        big = 10**30
        r = rec(inp=big, out=big, cached=big, cost=big)
        self.assertEqual(r.cost_microdollars, big)


class TestRecordFromMapping(unittest.TestCase):
    def test_parses_full_mapping(self):
        r = record_from_mapping(
            {"model": "a", "input_tokens": 3, "output_tokens": 2,
             "cached_input_tokens": 1, "cost_microdollars": 9}
        )
        self.assertEqual(r, TokenUsageRecord("a", 3, 2, 1, 9))

    def test_optional_keys_default(self):
        r = record_from_mapping({"model": "a", "input_tokens": 3, "output_tokens": 2})
        self.assertEqual(r, TokenUsageRecord("a", 3, 2, 0, None))

    def test_non_mapping_rejected(self):
        with self.assertRaises(TypeError):
            record_from_mapping(["model", 1, 2])

    def test_none_rejected(self):
        with self.assertRaises(TypeError):
            record_from_mapping(None)

    def test_missing_required_key_rejected(self):
        with self.assertRaises(TokenMeterError):
            record_from_mapping({"model": "a", "input_tokens": 1})

    def test_unknown_key_rejected(self):
        with self.assertRaises(TokenMeterError):
            record_from_mapping(
                {"model": "a", "input_tokens": 1, "output_tokens": 1, "colour": "red"}
            )

    def test_non_string_key_rejected_without_crash(self):
        with self.assertRaises(TokenMeterError):
            record_from_mapping(
                {"model": "a", "input_tokens": 1, "output_tokens": 1, 5: "x"}
            )

    def test_bad_value_type_propagates(self):
        with self.assertRaises(TypeError):
            record_from_mapping({"model": "a", "input_tokens": [1], "output_tokens": 1})

    def test_unhashable_model_rejected_by_type(self):
        with self.assertRaises(TypeError):
            record_from_mapping({"model": ["a"], "input_tokens": 1, "output_tokens": 1})


class TestAggregateEmptyAndTypes(unittest.TestCase):
    def test_empty_list_gives_empty_report(self):
        report = aggregate_token_usage([])
        self.assertEqual(report, TokenUsageReport(models=()))
        self.assertEqual(report.record_count, 0)
        self.assertEqual(report.cost_microdollars, 0)
        self.assertIsNone(report.cache_hit_ratio)

    def test_empty_tuple_and_generator(self):
        self.assertEqual(aggregate_token_usage(()).models, ())
        self.assertEqual(aggregate_token_usage(x for x in []).models, ())

    def test_string_rejected(self):
        with self.assertRaises(TypeError):
            aggregate_token_usage("abc")

    def test_bytes_rejected(self):
        with self.assertRaises(TypeError):
            aggregate_token_usage(b"abc")

    def test_single_mapping_rejected(self):
        with self.assertRaises(TypeError):
            aggregate_token_usage({"model": "a", "input_tokens": 1, "output_tokens": 1})

    def test_non_iterable_rejected(self):
        with self.assertRaises(TypeError):
            aggregate_token_usage(42)

    def test_none_rejected(self):
        with self.assertRaises(TypeError):
            aggregate_token_usage(None)

    def test_item_wrong_type_rejected(self):
        with self.assertRaises(TypeError):
            aggregate_token_usage([42])

    def test_item_none_rejected(self):
        with self.assertRaises(TypeError):
            aggregate_token_usage([None])

    def test_malformed_mapping_item_rejected(self):
        with self.assertRaises(TokenMeterError):
            aggregate_token_usage([{"model": "a"}])

    def test_list_item_inside_list_rejected(self):
        with self.assertRaises(TypeError):
            aggregate_token_usage([["a", 1, 1]])

    def test_bad_record_after_good_ones_still_rejected(self):
        good = rec()
        with self.assertRaises(TokenMeterError):
            aggregate_token_usage([good, {"model": "a", "input_tokens": -1, "output_tokens": 0}])


class TestAggregateTotals(unittest.TestCase):
    def test_mixed_mapping_and_record_inputs(self):
        report = aggregate_token_usage(
            [
                rec(model="a", inp=10, out=4, cached=2, cost=100),
                {"model": "a", "input_tokens": 20, "output_tokens": 6,
                 "cached_input_tokens": 5, "cost_microdollars": 300},
            ]
        )
        self.assertEqual(len(report.models), 1)
        s = report.models[0]
        self.assertEqual(s.model, "a")
        self.assertEqual(s.record_count, 2)
        self.assertEqual(s.input_tokens, 30)
        self.assertEqual(s.output_tokens, 10)
        self.assertEqual(s.cached_input_tokens, 7)
        self.assertEqual(s.cost_microdollars, 400)
        self.assertEqual(s.unknown_cost_records, 0)
        self.assertEqual(s.total_tokens, 40)

    def test_exact_integer_microdollar_total(self):
        report = aggregate_token_usage(
            [rec(cost=1), rec(cost=2), rec(cost=10**18 + 1)]
        )
        self.assertIsInstance(report.cost_microdollars, int)
        self.assertEqual(report.cost_microdollars, 10**18 + 4)

    def test_zero_cost_is_known_not_unknown(self):
        report = aggregate_token_usage([rec(cost=0)])
        self.assertEqual(report.cost_microdollars, 0)
        self.assertEqual(report.unknown_cost_records, 0)

    def test_unknown_cost_is_isolated_from_total(self):
        report = aggregate_token_usage([rec(inp=10, out=5, cost=None), rec(inp=1, out=1, cost=7)])
        self.assertEqual(report.cost_microdollars, 7)
        self.assertEqual(report.unknown_cost_records, 1)
        self.assertEqual(report.record_count, 2)
        self.assertEqual(report.input_tokens, 11)
        self.assertEqual(report.output_tokens, 6)

    def test_all_unknown_cost_gives_zero_total(self):
        report = aggregate_token_usage([rec(cost=None), rec(cost=None)])
        self.assertEqual(report.cost_microdollars, 0)
        self.assertEqual(report.unknown_cost_records, 2)

    def test_unknown_cost_record_still_counts_tokens(self):
        report = aggregate_token_usage([rec(inp=50, out=7, cached=10, cost=None)])
        self.assertEqual(report.input_tokens, 50)
        self.assertEqual(report.output_tokens, 7)
        self.assertEqual(report.cached_input_tokens, 10)

    def test_zero_token_record_counted(self):
        report = aggregate_token_usage([rec(inp=0, out=0, cost=0)])
        self.assertEqual(report.record_count, 1)
        self.assertIsNone(report.models[0].cache_hit_ratio)

    def test_models_are_separate_buckets(self):
        report = aggregate_token_usage([rec(model="b", cost=1), rec(model="a", cost=2)])
        self.assertEqual([m.model for m in report.models], ["a", "b"])
        self.assertEqual(report.models[0].cost_microdollars, 2)
        self.assertEqual(report.models[1].cost_microdollars, 1)

    def test_report_totals_sum_models(self):
        report = aggregate_token_usage(
            [rec(model="a", inp=3, out=1, cached=1, cost=5),
             rec(model="b", inp=4, out=2, cached=0, cost=None)]
        )
        self.assertEqual(report.record_count, 2)
        self.assertEqual(report.input_tokens, 7)
        self.assertEqual(report.output_tokens, 3)
        self.assertEqual(report.cached_input_tokens, 1)
        self.assertEqual(report.cost_microdollars, 5)
        self.assertEqual(report.unknown_cost_records, 1)

    def test_summary_is_frozen_dataclass(self):
        report = aggregate_token_usage([rec()])
        self.assertIsInstance(report.models[0], ModelUsageSummary)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.models[0].record_count = 9  # type: ignore[misc]


class TestCacheHitRatio(unittest.TestCase):
    def test_per_model_ratio(self):
        report = aggregate_token_usage([rec(inp=10, cached=4), rec(inp=10, cached=6)])
        self.assertEqual(report.models[0].cache_hit_ratio, 0.5)

    def test_overall_ratio(self):
        report = aggregate_token_usage(
            [rec(model="a", inp=4, cached=4), rec(model="b", inp=12, cached=0)]
        )
        self.assertEqual(report.cache_hit_ratio, 0.25)

    def test_no_cache_is_zero_ratio(self):
        report = aggregate_token_usage([rec(inp=9, cached=0)])
        self.assertEqual(report.cache_hit_ratio, 0.0)

    def test_full_cache_is_one(self):
        report = aggregate_token_usage([rec(inp=9, cached=9)])
        self.assertEqual(report.cache_hit_ratio, 1.0)

    def test_ratio_none_when_no_input(self):
        report = aggregate_token_usage([rec(inp=0, out=3)])
        self.assertIsNone(report.models[0].cache_hit_ratio)
        self.assertIsNone(report.cache_hit_ratio)


class TestDeterministicOrdering(unittest.TestCase):
    def test_output_independent_of_input_order(self):
        items = [rec(model="z", cost=1), rec(model="m", cost=2), rec(model="a", cost=3)]
        forward = aggregate_token_usage(items)
        backward = aggregate_token_usage(list(reversed(items)))
        self.assertEqual(forward, backward)
        self.assertEqual([m.model for m in forward.models], ["a", "m", "z"])

    def test_sorting_is_case_sensitive_codepoint_order(self):
        report = aggregate_token_usage([rec(model="b"), rec(model="B"), rec(model="a")])
        self.assertEqual([m.model for m in report.models], ["B", "a", "b"])

    def test_repeated_calls_are_equal(self):
        items = [rec(model="x", cost=4), {"model": "y", "input_tokens": 1, "output_tokens": 1}]
        self.assertEqual(aggregate_token_usage(items), aggregate_token_usage(items))

    def test_models_stored_as_tuple(self):
        report = aggregate_token_usage([rec()])
        self.assertIsInstance(report.models, tuple)


if __name__ == "__main__":
    unittest.main()
