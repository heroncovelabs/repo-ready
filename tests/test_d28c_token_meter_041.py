import unittest
from fractions import Fraction

from repo_ready.d28c_token_meter_041 import (
    MAX_COUNT,
    ModelUsage,
    UsageRecord,
    UsageSummary,
    aggregate_usage,
    cache_hit_ratio,
    usage_record_from_mapping,
)


def rec(model="m", inp=10, out=5, cached=0, cost=100) -> UsageRecord:
    return UsageRecord(model, inp, out, cached, cost)


class TestCacheHitRatio(unittest.TestCase):
    def test_exact_fraction(self) -> None:
        self.assertEqual(cache_hit_ratio(1, 3), Fraction(1, 3))

    def test_zero_input_gives_none(self) -> None:
        self.assertIsNone(cache_hit_ratio(0, 0))

    def test_full_and_no_cache(self) -> None:
        self.assertEqual(cache_hit_ratio(7, 7), Fraction(1))
        self.assertEqual(cache_hit_ratio(0, 7), Fraction(0))

    def test_cached_above_input_rejected(self) -> None:
        with self.assertRaises(ValueError):
            cache_hit_ratio(4, 3)

    def test_rejects_bad_types(self) -> None:
        for cached, total in ((1.0, 2), (1, "2"), (True, 2), (None, 2), (1, None)):
            with self.subTest(cached=cached, total=total):
                with self.assertRaises(TypeError):
                    cache_hit_ratio(cached, total)

    def test_rejects_negative_and_too_large(self) -> None:
        with self.assertRaises(ValueError):
            cache_hit_ratio(-1, 2)
        with self.assertRaises(ValueError):
            cache_hit_ratio(0, MAX_COUNT + 1)


class TestUsageRecordValidation(unittest.TestCase):
    def test_valid_record(self) -> None:
        r = UsageRecord("gpt", 10, 4, 3, 250)
        self.assertTrue(r.has_known_cost)
        self.assertEqual(r.cached_input_tokens, 3)

    def test_defaults(self) -> None:
        r = UsageRecord("gpt", 10, 4)
        self.assertEqual(r.cached_input_tokens, 0)
        self.assertIsNone(r.cost_microdollars)
        self.assertFalse(r.has_known_cost)

    def test_zero_values_allowed(self) -> None:
        r = UsageRecord("gpt", 0, 0, 0, 0)
        self.assertTrue(r.has_known_cost)

    def test_boundary_max_allowed(self) -> None:
        r = UsageRecord("gpt", MAX_COUNT, MAX_COUNT, MAX_COUNT, MAX_COUNT)
        self.assertEqual(r.cost_microdollars, MAX_COUNT)

    def test_model_must_be_str(self) -> None:
        for model in (None, 1, b"gpt", ["gpt"]):
            with self.subTest(model=model):
                with self.assertRaises(TypeError):
                    UsageRecord(model, 1, 1)

    def test_model_must_not_be_blank(self) -> None:
        for model in ("", "   "):
            with self.subTest(model=model):
                with self.assertRaises(ValueError):
                    UsageRecord(model, 1, 1)

    def test_counts_must_be_int(self) -> None:
        for value in (1.0, "1", None, True, [1]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    UsageRecord("m", value, 1)
                with self.assertRaises(TypeError):
                    UsageRecord("m", 1, value)
                with self.assertRaises(TypeError):
                    UsageRecord("m", 1, 1, value)
                if value is not None:  # None cost means "unknown" and is valid
                    with self.assertRaises(TypeError):
                        UsageRecord("m", 1, 1, 0, value)

    def test_counts_must_not_be_negative(self) -> None:
        with self.assertRaises(ValueError):
            UsageRecord("m", -1, 1)
        with self.assertRaises(ValueError):
            UsageRecord("m", 1, -1)
        with self.assertRaises(ValueError):
            UsageRecord("m", 1, 1, 0, -1)

    def test_counts_must_not_exceed_max(self) -> None:
        with self.assertRaises(ValueError):
            UsageRecord("m", MAX_COUNT + 1, 1)
        with self.assertRaises(ValueError):
            UsageRecord("m", 1, MAX_COUNT + 1)
        with self.assertRaises(ValueError):
            UsageRecord("m", 1, 1, 0, MAX_COUNT + 1)

    def test_cached_must_not_exceed_input(self) -> None:
        with self.assertRaises(ValueError):
            UsageRecord("m", 5, 1, 6)

    def test_is_immutable(self) -> None:
        r = rec()
        with self.assertRaises(AttributeError):
            r.model = "other"  # type: ignore[misc]


class TestUsageRecordFromMapping(unittest.TestCase):
    def test_full_mapping(self) -> None:
        r = usage_record_from_mapping(
            {"model": "m", "input_tokens": 9, "output_tokens": 2,
             "cached_input_tokens": 4, "cost_microdollars": 77}
        )
        self.assertEqual(r, UsageRecord("m", 9, 2, 4, 77))

    def test_optional_keys_default(self) -> None:
        r = usage_record_from_mapping({"model": "m", "input_tokens": 9, "output_tokens": 2})
        self.assertEqual(r, UsageRecord("m", 9, 2, 0, None))

    def test_explicit_none_cost_is_unknown(self) -> None:
        r = usage_record_from_mapping(
            {"model": "m", "input_tokens": 1, "output_tokens": 1, "cost_microdollars": None}
        )
        self.assertFalse(r.has_known_cost)

    def test_rejects_non_mapping(self) -> None:
        for data in (None, [("model", "m")], "model", 3):
            with self.subTest(data=data):
                with self.assertRaises(TypeError):
                    usage_record_from_mapping(data)  # type: ignore[arg-type]

    def test_rejects_missing_required_keys(self) -> None:
        with self.assertRaises(ValueError):
            usage_record_from_mapping({"model": "m", "input_tokens": 1})

    def test_rejects_unknown_keys(self) -> None:
        with self.assertRaises(ValueError):
            usage_record_from_mapping(
                {"model": "m", "input_tokens": 1, "output_tokens": 1, "tokens": 3}
            )

    def test_rejects_non_string_key_without_crashing_on_sort(self) -> None:
        with self.assertRaises(ValueError):
            usage_record_from_mapping(
                {"model": "m", "input_tokens": 1, "output_tokens": 1, 5: "x"}  # type: ignore[dict-item]
            )

    def test_wrong_value_types_rejected(self) -> None:
        with self.assertRaises(TypeError):
            usage_record_from_mapping({"model": "m", "input_tokens": "1", "output_tokens": 1})
        with self.assertRaises(TypeError):
            usage_record_from_mapping({"model": 1, "input_tokens": 1, "output_tokens": 1})
        with self.assertRaises(TypeError):
            usage_record_from_mapping(
                {"model": "m", "input_tokens": 1, "output_tokens": 1, "cost_microdollars": 1.5}
            )


class TestAggregateUsage(unittest.TestCase):
    def test_empty_input_gives_empty_summary(self) -> None:
        summary = aggregate_usage([])
        self.assertEqual(summary, UsageSummary(models=()))
        self.assertEqual(summary.record_count, 0)
        self.assertEqual(summary.known_cost_microdollars, 0)
        self.assertIsNone(summary.cache_hit_ratio)

    def test_accepts_generator(self) -> None:
        summary = aggregate_usage(rec(cost=i) for i in range(3))
        self.assertEqual(summary.known_cost_microdollars, 3)

    def test_single_record(self) -> None:
        summary = aggregate_usage([UsageRecord("a", 10, 4, 5, 1234)])
        self.assertEqual(len(summary.models), 1)
        m = summary.models[0]
        self.assertEqual(m.model, "a")
        self.assertEqual(m.record_count, 1)
        self.assertEqual(m.input_tokens, 10)
        self.assertEqual(m.output_tokens, 4)
        self.assertEqual(m.cached_input_tokens, 5)
        self.assertEqual(m.known_cost_microdollars, 1234)
        self.assertEqual(m.unknown_cost_records, 0)
        self.assertEqual(m.cache_hit_ratio, Fraction(1, 2))

    def test_totals_are_exact_integers(self) -> None:
        big = MAX_COUNT
        summary = aggregate_usage([rec("a", big, 0, 0, big), rec("a", big, 0, 0, big)])
        self.assertEqual(summary.known_cost_microdollars, 2 * big)
        self.assertIsInstance(summary.known_cost_microdollars, int)

    def test_groups_by_model_sorted_by_name(self) -> None:
        summary = aggregate_usage(
            [rec("zeta", cost=1), rec("alpha", cost=2), rec("zeta", cost=3), rec("Beta", cost=4)]
        )
        self.assertEqual([m.model for m in summary.models], ["Beta", "alpha", "zeta"])
        zeta = summary.models[2]
        self.assertEqual(zeta.record_count, 2)
        self.assertEqual(zeta.known_cost_microdollars, 4)

    def test_order_of_input_does_not_change_output(self) -> None:
        a = [rec("x", cost=1), rec("y", cost=2), rec("x", cost=3)]
        self.assertEqual(aggregate_usage(a), aggregate_usage(list(reversed(a))))

    def test_unknown_cost_isolated_from_totals(self) -> None:
        summary = aggregate_usage(
            [rec("m", inp=10, out=2, cached=4, cost=500), rec("m", inp=6, out=1, cached=0, cost=None)]
        )
        m = summary.models[0]
        self.assertEqual(m.known_cost_microdollars, 500)
        self.assertEqual(m.unknown_cost_records, 1)
        self.assertEqual(m.record_count, 2)
        # Tokens of the unknown-cost record still count.
        self.assertEqual(m.input_tokens, 16)
        self.assertEqual(m.output_tokens, 3)
        self.assertEqual(summary.unknown_cost_records, 1)

    def test_only_unknown_cost_gives_zero_known_cost(self) -> None:
        summary = aggregate_usage([rec("m", cost=None)])
        self.assertEqual(summary.known_cost_microdollars, 0)
        self.assertEqual(summary.unknown_cost_records, 1)

    def test_zero_cost_is_known(self) -> None:
        summary = aggregate_usage([rec("m", cost=0)])
        self.assertEqual(summary.unknown_cost_records, 0)

    def test_zero_input_model_has_no_ratio(self) -> None:
        summary = aggregate_usage([rec("m", inp=0, out=3, cached=0, cost=1)])
        self.assertIsNone(summary.models[0].cache_hit_ratio)
        self.assertIsNone(summary.cache_hit_ratio)

    def test_overall_totals_and_ratio(self) -> None:
        summary = aggregate_usage(
            [rec("a", inp=4, out=1, cached=1, cost=10), rec("b", inp=12, out=2, cached=3, cost=20)]
        )
        self.assertEqual(summary.record_count, 2)
        self.assertEqual(summary.input_tokens, 16)
        self.assertEqual(summary.output_tokens, 3)
        self.assertEqual(summary.cached_input_tokens, 4)
        self.assertEqual(summary.known_cost_microdollars, 30)
        self.assertEqual(summary.cache_hit_ratio, Fraction(1, 4))
        self.assertIsInstance(summary.models[0], ModelUsage)

    def test_rejects_non_record_items(self) -> None:
        for bad in ({"model": "m"}, ("m", 1, 1), None, 3, "m"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    aggregate_usage([rec(), bad])  # type: ignore[list-item]

    def test_rejects_list_inside_list_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage([[rec()]])  # type: ignore[list-item]

    def test_rejects_non_iterable_and_text_inputs(self) -> None:
        for bad in (None, 5, "abc", b"abc", {"a": rec()}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    aggregate_usage(bad)  # type: ignore[arg-type]

    def test_invalid_record_is_rejected_at_construction(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_usage([UsageRecord("m", 1, 1), UsageRecord("", 1, 1)])


if __name__ == "__main__":
    unittest.main()
