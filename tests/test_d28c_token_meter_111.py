import unittest
from dataclasses import FrozenInstanceError
from fractions import Fraction

from repo_ready.d28c_token_meter_111 import (
    ModelUsage,
    TokenMeterReport,
    TokenUsageRecord,
    UsageTotals,
    aggregate_usage,
    record_from_mapping,
)


def rec(model="m", inp=10, out=5, cached=0, cost=100):
    return TokenUsageRecord(
        model=model,
        input_tokens=inp,
        output_tokens=out,
        cached_input_tokens=cached,
        cost_microdollars=cost,
    )


class TestRecordValidation(unittest.TestCase):
    def test_valid_record_defaults(self):
        r = TokenUsageRecord(model="a", input_tokens=0, output_tokens=0)
        self.assertEqual(r.cached_input_tokens, 0)
        self.assertIsNone(r.cost_microdollars)

    def test_record_is_frozen(self):
        r = rec()
        with self.assertRaises(FrozenInstanceError):
            r.input_tokens = 1  # type: ignore[misc]

    def test_model_must_be_str(self):
        with self.assertRaises(TypeError):
            TokenUsageRecord(model=["a"], input_tokens=1, output_tokens=1)  # type: ignore[arg-type]

    def test_model_must_be_non_empty(self):
        with self.assertRaises(ValueError):
            TokenUsageRecord(model="", input_tokens=1, output_tokens=1)

    def test_model_must_not_be_blank(self):
        with self.assertRaises(ValueError):
            TokenUsageRecord(model="   ", input_tokens=1, output_tokens=1)

    def test_input_tokens_must_be_int(self):
        with self.assertRaises(TypeError):
            TokenUsageRecord(model="a", input_tokens=1.0, output_tokens=1)  # type: ignore[arg-type]

    def test_input_tokens_reject_bool(self):
        with self.assertRaises(TypeError):
            TokenUsageRecord(model="a", input_tokens=True, output_tokens=1)  # type: ignore[arg-type]

    def test_output_tokens_must_be_int(self):
        with self.assertRaises(TypeError):
            TokenUsageRecord(model="a", input_tokens=1, output_tokens="2")  # type: ignore[arg-type]

    def test_output_tokens_reject_bool(self):
        with self.assertRaises(TypeError):
            TokenUsageRecord(model="a", input_tokens=1, output_tokens=False)  # type: ignore[arg-type]

    def test_cached_tokens_must_be_int(self):
        with self.assertRaises(TypeError):
            TokenUsageRecord(model="a", input_tokens=1, output_tokens=1, cached_input_tokens=None)  # type: ignore[arg-type]

    def test_negative_tokens_rejected(self):
        with self.assertRaises(ValueError):
            TokenUsageRecord(model="a", input_tokens=-1, output_tokens=0)
        with self.assertRaises(ValueError):
            TokenUsageRecord(model="a", input_tokens=0, output_tokens=-1)
        with self.assertRaises(ValueError):
            TokenUsageRecord(model="a", input_tokens=0, output_tokens=0, cached_input_tokens=-1)

    def test_cached_cannot_exceed_input(self):
        with self.assertRaises(ValueError):
            TokenUsageRecord(model="a", input_tokens=5, output_tokens=0, cached_input_tokens=6)

    def test_cached_equal_to_input_allowed(self):
        r = TokenUsageRecord(model="a", input_tokens=5, output_tokens=0, cached_input_tokens=5)
        self.assertEqual(r.cached_input_tokens, 5)

    def test_cost_must_be_int_or_none(self):
        with self.assertRaises(TypeError):
            TokenUsageRecord(model="a", input_tokens=1, output_tokens=1, cost_microdollars=1.5)  # type: ignore[arg-type]

    def test_cost_reject_bool(self):
        with self.assertRaises(TypeError):
            TokenUsageRecord(model="a", input_tokens=1, output_tokens=1, cost_microdollars=True)  # type: ignore[arg-type]

    def test_negative_cost_rejected(self):
        with self.assertRaises(ValueError):
            TokenUsageRecord(model="a", input_tokens=1, output_tokens=1, cost_microdollars=-1)

    def test_zero_cost_allowed(self):
        self.assertEqual(rec(cost=0).cost_microdollars, 0)

    def test_huge_int_cost_is_exact(self):
        big = 10**30
        r = rec(cost=big)
        self.assertEqual(r.cost_microdollars, big)


class TestRecordFromMapping(unittest.TestCase):
    def test_full_mapping(self):
        r = record_from_mapping(
            {"model": "a", "input_tokens": 10, "output_tokens": 2,
             "cached_input_tokens": 4, "cost_microdollars": 7}
        )
        self.assertEqual(r, TokenUsageRecord("a", 10, 2, 4, 7))

    def test_optional_keys_default(self):
        r = record_from_mapping({"model": "a", "input_tokens": 1, "output_tokens": 1})
        self.assertEqual(r.cached_input_tokens, 0)
        self.assertIsNone(r.cost_microdollars)

    def test_explicit_none_cost_is_unknown(self):
        r = record_from_mapping(
            {"model": "a", "input_tokens": 1, "output_tokens": 1, "cost_microdollars": None}
        )
        self.assertIsNone(r.cost_microdollars)

    def test_not_a_mapping_rejected(self):
        with self.assertRaises(TypeError):
            record_from_mapping(["model", "a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            record_from_mapping(None)  # type: ignore[arg-type]

    def test_non_str_key_rejected(self):
        with self.assertRaises(TypeError):
            record_from_mapping({1: "x", "model": "a", "input_tokens": 1, "output_tokens": 1})  # type: ignore[dict-item]

    def test_missing_required_key_rejected(self):
        with self.assertRaises(ValueError):
            record_from_mapping({"model": "a", "input_tokens": 1})

    def test_unknown_key_rejected(self):
        with self.assertRaises(ValueError):
            record_from_mapping(
                {"model": "a", "input_tokens": 1, "output_tokens": 1, "extra": 0}
            )

    def test_wrong_value_type_propagates(self):
        with self.assertRaises(TypeError):
            record_from_mapping({"model": "a", "input_tokens": "1", "output_tokens": 1})

    def test_invalid_value_propagates(self):
        with self.assertRaises(ValueError):
            record_from_mapping({"model": "a", "input_tokens": -1, "output_tokens": 1})


class TestAggregateEmptyAndErrors(unittest.TestCase):
    def test_empty_input(self):
        report = aggregate_usage([])
        self.assertIsInstance(report, TokenMeterReport)
        self.assertEqual(report.models, ())
        self.assertEqual(report.totals, UsageTotals())
        self.assertIsNone(report.totals.cache_hit_ratio)

    def test_generator_input(self):
        report = aggregate_usage(rec(model=m) for m in ["a", "b"])
        self.assertEqual(report.totals.record_count, 2)

    def test_none_rejected(self):
        with self.assertRaises(TypeError):
            aggregate_usage(None)  # type: ignore[arg-type]

    def test_single_record_not_iterable_rejected(self):
        with self.assertRaises(TypeError):
            aggregate_usage(rec())  # type: ignore[arg-type]

    def test_mapping_rejected(self):
        with self.assertRaises(TypeError):
            aggregate_usage({"model": "a"})  # type: ignore[arg-type]

    def test_string_rejected(self):
        with self.assertRaises(TypeError):
            aggregate_usage("abc")  # type: ignore[arg-type]

    def test_bytes_rejected(self):
        with self.assertRaises(TypeError):
            aggregate_usage(b"abc")  # type: ignore[arg-type]

    def test_non_iterable_rejected(self):
        with self.assertRaises(TypeError):
            aggregate_usage(42)  # type: ignore[arg-type]

    def test_non_record_item_rejected(self):
        with self.assertRaises(TypeError):
            aggregate_usage([rec(), {"model": "a"}])  # type: ignore[list-item]

    def test_list_item_rejected_without_hashing(self):
        with self.assertRaises(TypeError):
            aggregate_usage([[1, 2]])  # type: ignore[list-item]

    def test_none_item_rejected(self):
        with self.assertRaises(TypeError):
            aggregate_usage([None])  # type: ignore[list-item]

    def test_error_index_reported(self):
        with self.assertRaisesRegex(TypeError, r"records\[1\]"):
            aggregate_usage([rec(), "bad"])  # type: ignore[list-item]


class TestAggregateTotals(unittest.TestCase):
    def test_exact_integer_sums(self):
        report = aggregate_usage([rec(inp=10, out=2, cached=4, cost=1),
                                  rec(inp=20, out=3, cached=0, cost=2)])
        t = report.totals
        self.assertEqual(t.record_count, 2)
        self.assertEqual(t.priced_record_count, 2)
        self.assertEqual(t.unknown_cost_record_count, 0)
        self.assertEqual(t.input_tokens, 30)
        self.assertEqual(t.output_tokens, 5)
        self.assertEqual(t.cached_input_tokens, 4)
        self.assertEqual(t.total_cost_microdollars, 3)
        self.assertIsInstance(t.total_cost_microdollars, int)

    def test_no_float_drift(self):
        records = [rec(cost=1) for _ in range(10**5)]
        report = aggregate_usage(records)
        self.assertEqual(report.totals.total_cost_microdollars, 10**5)
        self.assertIsInstance(report.totals.total_cost_microdollars, int)

    def test_zero_cost_record_counts_as_priced(self):
        report = aggregate_usage([rec(cost=0)])
        self.assertEqual(report.totals.priced_record_count, 1)
        self.assertEqual(report.totals.unknown_cost_record_count, 0)

    def test_all_zero_tokens_ratio_none(self):
        report = aggregate_usage([rec(inp=0, out=0, cached=0, cost=0)])
        self.assertIsNone(report.totals.cache_hit_ratio)

    def test_cache_hit_ratio_exact_fraction(self):
        report = aggregate_usage([rec(inp=3, cached=1, cost=0),
                                  rec(inp=0, cached=0, cost=0)])
        self.assertEqual(report.totals.cache_hit_ratio, Fraction(1, 3))
        self.assertIsInstance(report.totals.cache_hit_ratio, Fraction)

    def test_cache_hit_ratio_full_and_zero(self):
        full = aggregate_usage([rec(inp=7, cached=7)]).totals.cache_hit_ratio
        none = aggregate_usage([rec(inp=7, cached=0)]).totals.cache_hit_ratio
        self.assertEqual(full, 1)
        self.assertEqual(none, 0)

    def test_huge_token_counts_exact(self):
        big = 10**25
        report = aggregate_usage([rec(inp=big, cached=big // 2, cost=big)])
        self.assertEqual(report.totals.input_tokens, big)
        self.assertEqual(report.totals.cache_hit_ratio, Fraction(1, 2))


class TestUnknownCostIsolation(unittest.TestCase):
    def test_unknown_cost_excluded_from_cost_but_counted_in_tokens(self):
        report = aggregate_usage([
            rec(model="a", inp=10, out=4, cached=5, cost=100),
            rec(model="a", inp=6, out=2, cached=0, cost=None),
        ])
        t = report.totals
        self.assertEqual(t.total_cost_microdollars, 100)
        self.assertEqual(t.priced_record_count, 1)
        self.assertEqual(t.unknown_cost_record_count, 1)
        self.assertEqual(t.unknown_cost_input_tokens, 6)
        self.assertEqual(t.unknown_cost_output_tokens, 2)
        self.assertEqual(t.input_tokens, 16)
        self.assertEqual(t.output_tokens, 6)
        self.assertEqual(t.cache_hit_ratio, Fraction(5, 16))

    def test_all_unknown_cost(self):
        report = aggregate_usage([rec(cost=None), rec(cost=None)])
        self.assertEqual(report.totals.total_cost_microdollars, 0)
        self.assertEqual(report.totals.priced_record_count, 0)
        self.assertEqual(report.totals.unknown_cost_record_count, 2)

    def test_unknown_cost_isolated_per_model(self):
        report = aggregate_usage([
            rec(model="a", cost=None, inp=3, out=1),
            rec(model="b", cost=50, inp=4, out=2),
        ])
        by_name = {m.model: m.totals for m in report.models}
        self.assertEqual(by_name["a"].total_cost_microdollars, 0)
        self.assertEqual(by_name["a"].unknown_cost_record_count, 1)
        self.assertEqual(by_name["b"].total_cost_microdollars, 50)
        self.assertEqual(by_name["b"].unknown_cost_record_count, 0)


class TestPerModelAndOrdering(unittest.TestCase):
    def test_models_sorted_by_name(self):
        report = aggregate_usage([rec(model="zeta"), rec(model="alpha"), rec(model="Mid")])
        self.assertEqual([m.model for m in report.models], ["Mid", "alpha", "zeta"])
        self.assertTrue(all(isinstance(m, ModelUsage) for m in report.models))

    def test_per_model_totals(self):
        report = aggregate_usage([
            rec(model="a", inp=10, out=1, cached=5, cost=10),
            rec(model="b", inp=4, out=2, cached=0, cost=3),
            rec(model="a", inp=10, out=3, cached=0, cost=20),
        ])
        a = report.models[0]
        self.assertEqual(a.model, "a")
        self.assertEqual(a.totals.record_count, 2)
        self.assertEqual(a.totals.input_tokens, 20)
        self.assertEqual(a.totals.output_tokens, 4)
        self.assertEqual(a.totals.total_cost_microdollars, 30)
        self.assertEqual(a.totals.cache_hit_ratio, Fraction(1, 4))
        b = report.models[1]
        self.assertEqual(b.totals.total_cost_microdollars, 3)
        self.assertEqual(b.totals.cache_hit_ratio, Fraction(0))

    def test_per_model_sums_equal_overall(self):
        records = [rec(model=m, inp=i, out=i, cached=i // 2, cost=i)
                   for i, m in enumerate("abcabc", start=1)]
        report = aggregate_usage(records)
        self.assertEqual(sum(m.totals.input_tokens for m in report.models),
                         report.totals.input_tokens)
        self.assertEqual(sum(m.totals.total_cost_microdollars for m in report.models),
                         report.totals.total_cost_microdollars)
        self.assertEqual(sum(m.totals.record_count for m in report.models), 6)

    def test_order_of_input_does_not_change_output(self):
        records = [rec(model="b", cost=1), rec(model="a", cost=None), rec(model="a", cost=2)]
        self.assertEqual(aggregate_usage(records), aggregate_usage(list(reversed(records))))

    def test_aggregation_does_not_mutate_inputs(self):
        records = [rec(model="b"), rec(model="a")]
        snapshot = list(records)
        aggregate_usage(records)
        self.assertEqual(records, snapshot)

    def test_report_is_frozen(self):
        report = aggregate_usage([rec()])
        with self.assertRaises(FrozenInstanceError):
            report.totals = UsageTotals()  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
