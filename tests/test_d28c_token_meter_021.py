import unittest
from fractions import Fraction

from repo_ready.d28c_token_meter_021 import (
    ModelUsage,
    UsageRecord,
    UsageSummary,
    UsageTotals,
    aggregate_usage,
    usage_record_from_mapping,
)


def rec(model="m", inp=0, out=0, cached=0, cost=None):
    return UsageRecord(
        model=model,
        input_tokens=inp,
        output_tokens=out,
        cached_input_tokens=cached,
        cost_microdollars=cost,
    )


class TestUsageRecordValidation(unittest.TestCase):
    def test_valid_record_defaults(self):
        r = UsageRecord(model="a", input_tokens=3, output_tokens=2)
        self.assertEqual(r.cached_input_tokens, 0)
        self.assertIsNone(r.cost_microdollars)
        self.assertFalse(r.has_known_cost)

    def test_known_cost_flag(self):
        self.assertTrue(rec(cost=0).has_known_cost)

    def test_model_must_be_nonempty_str(self):
        with self.assertRaises(TypeError):
            rec(model=None)
        with self.assertRaises(TypeError):
            rec(model=b"m")
        with self.assertRaises(ValueError):
            rec(model="")
        with self.assertRaises(ValueError):
            rec(model="   ")

    def test_bool_is_not_an_int_token_count(self):
        with self.assertRaises(TypeError):
            rec(inp=True)
        with self.assertRaises(TypeError):
            rec(out=False)
        with self.assertRaises(TypeError):
            rec(cached=True)

    def test_float_token_count_rejected(self):
        with self.assertRaises(TypeError):
            rec(inp=1.0)
        with self.assertRaises(TypeError):
            rec(out="1")

    def test_negative_tokens_rejected(self):
        with self.assertRaises(ValueError):
            rec(inp=-1)
        with self.assertRaises(ValueError):
            rec(out=-1)
        with self.assertRaises(ValueError):
            rec(cached=-1)

    def test_cached_cannot_exceed_input(self):
        with self.assertRaises(ValueError):
            rec(inp=5, cached=6)
        self.assertEqual(rec(inp=5, cached=5).cached_input_tokens, 5)

    def test_cost_type_and_range(self):
        with self.assertRaises(TypeError):
            rec(cost=1.5)
        with self.assertRaises(TypeError):
            rec(cost=True)
        with self.assertRaises(ValueError):
            rec(cost=-1)
        self.assertEqual(rec(cost=0).cost_microdollars, 0)

    def test_huge_integers_are_accepted_exactly(self):
        big = 10 ** 400
        r = rec(inp=big, out=big, cached=big, cost=big)
        self.assertEqual(r.cost_microdollars, big)


class TestUsageRecordFromMapping(unittest.TestCase):
    def test_full_mapping(self):
        r = usage_record_from_mapping(
            {"model": "a", "input_tokens": 4, "output_tokens": 1,
             "cached_input_tokens": 2, "cost_microdollars": 9}
        )
        self.assertEqual(r, UsageRecord("a", 4, 1, 2, 9))

    def test_optional_keys_default(self):
        r = usage_record_from_mapping({"model": "a", "input_tokens": 4, "output_tokens": 1})
        self.assertEqual(r, UsageRecord("a", 4, 1, 0, None))

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            usage_record_from_mapping(["model", 1, 2])
        with self.assertRaises(TypeError):
            usage_record_from_mapping(None)

    def test_rejects_unknown_keys(self):
        with self.assertRaises(ValueError):
            usage_record_from_mapping(
                {"model": "a", "input_tokens": 1, "output_tokens": 1, "extra": 1}
            )

    def test_rejects_missing_required_keys(self):
        with self.assertRaises(ValueError):
            usage_record_from_mapping({"model": "a", "input_tokens": 1})
        with self.assertRaises(ValueError):
            usage_record_from_mapping({"input_tokens": 1, "output_tokens": 1})

    def test_rejects_non_str_key_without_crashing_on_sort(self):
        with self.assertRaises(ValueError):
            usage_record_from_mapping(
                {"model": "a", "input_tokens": 1, "output_tokens": 1, 3: "x"}
            )

    def test_propagates_value_validation(self):
        with self.assertRaises(TypeError):
            usage_record_from_mapping({"model": "a", "input_tokens": "1", "output_tokens": 1})
        with self.assertRaises(ValueError):
            usage_record_from_mapping({"model": "a", "input_tokens": 1, "output_tokens": -1})


class TestAggregateUsage(unittest.TestCase):
    def test_empty_input_gives_empty_summary(self):
        s = aggregate_usage([])
        self.assertEqual(s.by_model, ())
        self.assertEqual(s.total, UsageTotals())
        self.assertIsNone(s.total.cache_hit_ratio)
        self.assertFalse(s.has_unknown_cost)

    def test_empty_tuple_and_generator_accepted(self):
        self.assertEqual(aggregate_usage(()).total.record_count, 0)
        self.assertEqual(aggregate_usage(r for r in []).total.record_count, 0)

    def test_single_model_totals(self):
        s = aggregate_usage([
            rec("a", inp=10, out=4, cached=5, cost=100),
            rec("a", inp=6, out=2, cached=0, cost=50),
        ])
        self.assertEqual(len(s.by_model), 1)
        m = s.by_model[0]
        self.assertIsInstance(m, ModelUsage)
        self.assertEqual(m.model, "a")
        self.assertEqual(m.record_count, 2)
        self.assertEqual(m.input_tokens, 16)
        self.assertEqual(m.output_tokens, 6)
        self.assertEqual(m.total_tokens, 22)
        self.assertEqual(m.cached_input_tokens, 5)
        self.assertEqual(m.known_cost_microdollars, 150)
        self.assertEqual(m.unknown_cost_records, 0)
        self.assertEqual(m.cache_hit_ratio, Fraction(5, 16))
        self.assertEqual(s.total.known_cost_microdollars, 150)

    def test_models_sorted_by_name_regardless_of_input_order(self):
        s = aggregate_usage([rec("zeta", inp=1), rec("alpha", inp=1), rec("mid", inp=1)])
        self.assertEqual([m.model for m in s.by_model], ["alpha", "mid", "zeta"])

    def test_output_is_independent_of_input_order(self):
        items = [rec("b", inp=3, cost=7), rec("a", inp=2, cost=1), rec("b", inp=5, cached=1)]
        self.assertEqual(aggregate_usage(items), aggregate_usage(list(reversed(items))))

    def test_same_model_records_are_merged(self):
        s = aggregate_usage([rec("a", inp=1, cost=1), rec("a", inp=1, cost=2)])
        self.assertEqual(len(s.by_model), 1)
        self.assertEqual(s.by_model[0].known_cost_microdollars, 3)

    def test_unknown_cost_isolated_from_cost_total(self):
        s = aggregate_usage([
            rec("a", inp=10, out=5, cost=100),
            rec("a", inp=20, out=7, cost=None),
            rec("b", inp=1, out=1, cost=None),
        ])
        a = s.by_model[0]
        b = s.by_model[1]
        self.assertEqual(a.known_cost_microdollars, 100)
        self.assertEqual(a.unknown_cost_records, 1)
        self.assertEqual(a.input_tokens, 30)
        self.assertEqual(b.known_cost_microdollars, 0)
        self.assertEqual(b.unknown_cost_records, 1)
        self.assertEqual(s.total.known_cost_microdollars, 100)
        self.assertEqual(s.total.unknown_cost_records, 2)
        self.assertEqual(s.total.input_tokens, 31)
        self.assertTrue(s.has_unknown_cost)

    def test_zero_cost_is_known_not_unknown(self):
        s = aggregate_usage([rec("a", inp=1, cost=0)])
        self.assertEqual(s.total.unknown_cost_records, 0)
        self.assertFalse(s.has_unknown_cost)

    def test_all_unknown_cost_gives_zero_total(self):
        s = aggregate_usage([rec("a", inp=1), rec("a", inp=1)])
        self.assertEqual(s.total.known_cost_microdollars, 0)
        self.assertEqual(s.total.unknown_cost_records, 2)

    def test_cache_hit_ratio_exact_fraction(self):
        s = aggregate_usage([rec("a", inp=3, cached=1), rec("a", inp=3, cached=1)])
        self.assertEqual(s.total.cache_hit_ratio, Fraction(1, 3))
        self.assertIsInstance(s.total.cache_hit_ratio, Fraction)

    def test_cache_hit_ratio_boundaries(self):
        full = aggregate_usage([rec("a", inp=4, cached=4)])
        none = aggregate_usage([rec("a", inp=4, cached=0)])
        zero_input = aggregate_usage([rec("a", inp=0, out=3)])
        self.assertEqual(full.total.cache_hit_ratio, 1)
        self.assertEqual(none.total.cache_hit_ratio, 0)
        self.assertIsNone(zero_input.total.cache_hit_ratio)
        self.assertIsNone(zero_input.by_model[0].cache_hit_ratio)

    def test_huge_totals_stay_exact(self):
        big = 10 ** 30
        s = aggregate_usage([rec("a", inp=big, cost=big), rec("a", inp=1, cost=1)])
        self.assertEqual(s.total.known_cost_microdollars, big + 1)
        self.assertEqual(s.total.input_tokens, big + 1)

    def test_summary_types(self):
        s = aggregate_usage([rec("a", inp=1)])
        self.assertIsInstance(s, UsageSummary)
        self.assertIsInstance(s.by_model, tuple)
        self.assertIsInstance(s.total, UsageTotals)

    def test_rejects_non_iterable_records(self):
        with self.assertRaises(TypeError):
            aggregate_usage(5)
        with self.assertRaises(TypeError):
            aggregate_usage(None)

    def test_rejects_str_bytes_and_mapping_containers(self):
        for bad in ("abc", b"abc", {"model": "a"}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    aggregate_usage(bad)

    def test_rejects_dict_records(self):
        with self.assertRaises(TypeError):
            aggregate_usage([{"model": "a", "input_tokens": 1, "output_tokens": 1}])

    def test_rejects_list_element_without_hashing_it(self):
        with self.assertRaises(TypeError):
            aggregate_usage([["a", 1, 1]])

    def test_rejects_none_element(self):
        with self.assertRaises(TypeError):
            aggregate_usage([rec("a", inp=1), None])

    def test_rejects_subclass_free_lookalike(self):
        with self.assertRaises(TypeError):
            aggregate_usage([("a", 1, 1, 0, None)])


if __name__ == "__main__":
    unittest.main()
