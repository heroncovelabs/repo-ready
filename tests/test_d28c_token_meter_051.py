import unittest
from dataclasses import FrozenInstanceError
from fractions import Fraction

from repo_ready.d28c_token_meter_051 import (
    ModelPrice,
    ModelSummary,
    TokenSummary,
    UsageRecord,
    parse_usage_record,
    summarize_usage,
)

# 1 USD per million input tokens, 2 USD per million output, cached at 0.1 USD.
PRICES = {
    "alpha": ModelPrice(
        input_per_mtok=1_000_000,
        output_per_mtok=2_000_000,
        cached_input_per_mtok=100_000,
    ),
    "beta": ModelPrice(input_per_mtok=500_000, output_per_mtok=1_500_000),
}


def rec(model: str, inp: int, out: int, cached: int = 0) -> UsageRecord:
    return UsageRecord(model, inp, out, cached)


class TestUsageRecord(unittest.TestCase):
    def test_defaults_cached_to_zero(self) -> None:
        self.assertEqual(UsageRecord("m", 10, 5).cached_input_tokens, 0)

    def test_is_frozen(self) -> None:
        r = rec("m", 1, 1)
        with self.assertRaises(FrozenInstanceError):
            r.input_tokens = 2  # type: ignore[misc]

    def test_cached_equal_to_input_is_allowed(self) -> None:
        self.assertEqual(rec("m", 7, 0, 7).cached_input_tokens, 7)

    def test_zero_tokens_are_allowed(self) -> None:
        r = rec("m", 0, 0, 0)
        self.assertEqual((r.input_tokens, r.output_tokens), (0, 0))

    def test_rejects_non_string_model(self) -> None:
        with self.assertRaises(TypeError):
            UsageRecord(42, 1, 1)  # type: ignore[arg-type]

    def test_rejects_list_model_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            UsageRecord(["m"], 1, 1)  # type: ignore[arg-type]

    def test_rejects_empty_model(self) -> None:
        with self.assertRaises(ValueError):
            UsageRecord("", 1, 1)

    def test_rejects_whitespace_model(self) -> None:
        with self.assertRaises(ValueError):
            UsageRecord("   ", 1, 1)

    def test_rejects_float_input_tokens(self) -> None:
        with self.assertRaises(TypeError):
            UsageRecord("m", 1.0, 1)  # type: ignore[arg-type]

    def test_rejects_bool_output_tokens(self) -> None:
        with self.assertRaises(TypeError):
            UsageRecord("m", 1, True)  # type: ignore[arg-type]

    def test_rejects_string_cached_tokens(self) -> None:
        with self.assertRaises(TypeError):
            UsageRecord("m", 1, 1, "1")  # type: ignore[arg-type]

    def test_rejects_negative_input_tokens(self) -> None:
        with self.assertRaises(ValueError):
            UsageRecord("m", -1, 0)

    def test_rejects_negative_output_tokens(self) -> None:
        with self.assertRaises(ValueError):
            UsageRecord("m", 0, -1)

    def test_rejects_negative_cached_tokens(self) -> None:
        with self.assertRaises(ValueError):
            UsageRecord("m", 5, 0, -1)

    def test_rejects_cached_above_input(self) -> None:
        with self.assertRaises(ValueError):
            UsageRecord("m", 5, 0, 6)

    def test_accepts_huge_integers_without_overflow(self) -> None:
        big = 10**400
        r = rec("m", big, big, big)
        self.assertEqual(r.input_tokens, big)


class TestModelPrice(unittest.TestCase):
    def test_rejects_float_price(self) -> None:
        with self.assertRaises(TypeError):
            ModelPrice(input_per_mtok=1.5, output_per_mtok=1)  # type: ignore[arg-type]

    def test_rejects_bool_price(self) -> None:
        with self.assertRaises(TypeError):
            ModelPrice(input_per_mtok=1, output_per_mtok=False)  # type: ignore[arg-type]

    def test_rejects_negative_price(self) -> None:
        with self.assertRaises(ValueError):
            ModelPrice(input_per_mtok=-1, output_per_mtok=0)

    def test_rejects_bad_cached_price(self) -> None:
        with self.assertRaises(TypeError):
            ModelPrice(input_per_mtok=1, output_per_mtok=1, cached_input_per_mtok="0")  # type: ignore[arg-type]

    def test_zero_price_is_allowed(self) -> None:
        self.assertEqual(ModelPrice(0, 0).input_per_mtok, 0)


class TestParseUsageRecord(unittest.TestCase):
    def test_parses_full_mapping(self) -> None:
        r = parse_usage_record(
            {"model": "alpha", "input_tokens": 10, "output_tokens": 4, "cached_input_tokens": 3}
        )
        self.assertEqual(r, UsageRecord("alpha", 10, 4, 3))

    def test_cached_key_is_optional(self) -> None:
        r = parse_usage_record({"model": "alpha", "input_tokens": 10, "output_tokens": 4})
        self.assertEqual(r.cached_input_tokens, 0)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            parse_usage_record(["alpha", 1, 1])  # type: ignore[arg-type]

    def test_rejects_string_record(self) -> None:
        with self.assertRaises(TypeError):
            parse_usage_record("alpha")  # type: ignore[arg-type]

    def test_rejects_none_record(self) -> None:
        with self.assertRaises(TypeError):
            parse_usage_record(None)  # type: ignore[arg-type]

    def test_missing_model_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_usage_record({"input_tokens": 1, "output_tokens": 1})

    def test_missing_input_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_usage_record({"model": "alpha", "output_tokens": 1})

    def test_missing_output_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_usage_record({"model": "alpha", "input_tokens": 1})

    def test_unknown_key_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_usage_record(
                {"model": "alpha", "input_tokens": 1, "output_tokens": 1, "currency": "EUR"}
            )

    def test_non_string_key_is_rejected_without_crash(self) -> None:
        with self.assertRaises(ValueError):
            parse_usage_record(
                {"model": "alpha", "input_tokens": 1, "output_tokens": 1, 7: "x"}
            )

    def test_none_value_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_usage_record({"model": "alpha", "input_tokens": None, "output_tokens": 1})

    def test_list_model_value_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_usage_record({"model": ["alpha"], "input_tokens": 1, "output_tokens": 1})


class TestSummarizeHappyPath(unittest.TestCase):
    def test_exact_cost_without_cache(self) -> None:
        s = summarize_usage([rec("beta", 1_000_000, 0)], PRICES)
        self.assertEqual(s.models[0].cost_microdollars, 500_000)

    def test_cached_tokens_use_cached_rate(self) -> None:
        # 1M input, 1M cached at 0.1 USD/M => 100_000 uM for cache, output 0.
        s = summarize_usage([rec("alpha", 1_000_000, 0, 1_000_000)], PRICES)
        self.assertEqual(s.models[0].cost_microdollars, 100_000)

    def test_mixed_cached_and_uncached(self) -> None:
        # uncached 600_000 * 1 + cached 400_000 * 0.1 + output 250_000 * 2
        # = 600_000 + 40_000 + 500_000 = 1_140_000
        s = summarize_usage([rec("alpha", 1_000_000, 250_000, 400_000)], PRICES)
        self.assertEqual(s.models[0].cost_microdollars, 1_140_000)

    def test_cached_falls_back_to_input_rate(self) -> None:
        # beta has no cached price: 1M cached at input rate 0.5 USD/M.
        s = summarize_usage([rec("beta", 1_000_000, 0, 1_000_000)], PRICES)
        self.assertEqual(s.models[0].cost_microdollars, 500_000)

    def test_records_of_same_model_are_summed(self) -> None:
        s = summarize_usage(
            [rec("alpha", 100, 10), rec("alpha", 200, 20, 50)], PRICES
        )
        m = s.models[0]
        self.assertEqual(m.records, 2)
        self.assertEqual(m.input_tokens, 300)
        self.assertEqual(m.output_tokens, 30)
        self.assertEqual(m.cached_input_tokens, 50)

    def test_rounding_is_applied_once_per_model(self) -> None:
        # 1 token at 1 microdollar/Mtok is 0.000001 -> rounds to 0.
        # 500_000 tokens at 1 microdollar/Mtok is 0.5 -> rounds half up to 1.
        prices = {"tiny": ModelPrice(input_per_mtok=1, output_per_mtok=0)}
        self.assertEqual(
            summarize_usage([rec("tiny", 1, 0)], prices).models[0].cost_microdollars, 0
        )
        self.assertEqual(
            summarize_usage([rec("tiny", 500_000, 0)], prices).models[0].cost_microdollars, 1
        )
        self.assertEqual(
            summarize_usage([rec("tiny", 499_999, 0)], prices).models[0].cost_microdollars, 0
        )

    def test_total_is_sum_of_priced_models(self) -> None:
        s = summarize_usage(
            [rec("alpha", 1_000_000, 0), rec("beta", 1_000_000, 0)], PRICES
        )
        self.assertEqual(s.total_microdollars, 1_500_000)

    def test_huge_counts_stay_exact(self) -> None:
        big = 10**30
        s = summarize_usage([rec("beta", big, 0)], PRICES)
        self.assertEqual(s.models[0].cost_microdollars, big // 2)
        self.assertEqual(s.total_microdollars, big // 2)

    def test_returns_token_summary_and_model_summaries(self) -> None:
        s = summarize_usage([rec("alpha", 1, 1)], PRICES)
        self.assertIsInstance(s, TokenSummary)
        self.assertIsInstance(s.models[0], ModelSummary)

    def test_accepts_mapping_records(self) -> None:
        s = summarize_usage(
            [{"model": "beta", "input_tokens": 1_000_000, "output_tokens": 0}], PRICES
        )
        self.assertEqual(s.total_microdollars, 500_000)

    def test_accepts_mixed_record_kinds(self) -> None:
        s = summarize_usage(
            [rec("beta", 1, 0), {"model": "beta", "input_tokens": 2, "output_tokens": 0}],
            PRICES,
        )
        self.assertEqual(s.total_input_tokens, 3)

    def test_accepts_generator_input(self) -> None:
        s = summarize_usage((rec("beta", i, 0) for i in range(3)), PRICES)
        self.assertEqual(s.total_records, 3)

    def test_price_table_can_be_any_mapping(self) -> None:
        from types import MappingProxyType

        s = summarize_usage([rec("beta", 1_000_000, 0)], MappingProxyType(PRICES))
        self.assertEqual(s.total_microdollars, 500_000)

    def test_price_table_is_not_mutated(self) -> None:
        before = dict(PRICES)
        summarize_usage([rec("beta", 1, 1)], PRICES)
        self.assertEqual(PRICES, before)


class TestCacheHitRatio(unittest.TestCase):
    def test_per_model_ratio_is_exact_fraction(self) -> None:
        s = summarize_usage([rec("alpha", 3, 0, 1)], PRICES)
        self.assertEqual(s.models[0].cache_hit_ratio, Fraction(1, 3))

    def test_total_ratio_pools_tokens(self) -> None:
        s = summarize_usage(
            [rec("alpha", 10, 0, 10), rec("beta", 30, 0, 0)], PRICES
        )
        self.assertEqual(s.cache_hit_ratio, Fraction(10, 40))

    def test_zero_cache_hits_gives_zero_ratio(self) -> None:
        s = summarize_usage([rec("alpha", 5, 0, 0)], PRICES)
        self.assertEqual(s.models[0].cache_hit_ratio, Fraction(0))

    def test_full_cache_hit_gives_one(self) -> None:
        s = summarize_usage([rec("alpha", 5, 0, 5)], PRICES)
        self.assertEqual(s.cache_hit_ratio, Fraction(1))

    def test_ratio_is_none_without_input_tokens(self) -> None:
        s = summarize_usage([rec("alpha", 0, 9)], PRICES)
        self.assertIsNone(s.models[0].cache_hit_ratio)
        self.assertIsNone(s.cache_hit_ratio)

    def test_ratio_is_not_float(self) -> None:
        s = summarize_usage([rec("alpha", 3, 0, 1)], PRICES)
        self.assertNotIsInstance(s.cache_hit_ratio, float)


class TestUnknownCostIsolation(unittest.TestCase):
    def test_unpriced_model_has_no_cost(self) -> None:
        s = summarize_usage([rec("gamma", 100, 100)], PRICES)
        self.assertIsNone(s.models[0].cost_microdollars)

    def test_unpriced_model_excluded_from_total(self) -> None:
        s = summarize_usage(
            [rec("beta", 1_000_000, 0), rec("gamma", 9_000_000, 9_000_000)], PRICES
        )
        self.assertEqual(s.total_microdollars, 500_000)

    def test_unpriced_tokens_still_counted_in_totals(self) -> None:
        s = summarize_usage([rec("gamma", 7, 3, 2)], PRICES)
        self.assertEqual(s.total_input_tokens, 7)
        self.assertEqual(s.total_output_tokens, 3)
        self.assertEqual(s.total_cached_input_tokens, 2)

    def test_unknown_models_listed_and_tokens_isolated(self) -> None:
        s = summarize_usage(
            [rec("gamma", 7, 3), rec("alpha", 1, 1), rec("delta", 2, 4)], PRICES
        )
        self.assertEqual(s.unknown_cost_models, ("delta", "gamma"))
        self.assertEqual(s.unknown_cost_input_tokens, 9)
        self.assertEqual(s.unknown_cost_output_tokens, 7)

    def test_no_unknown_models_when_all_priced(self) -> None:
        s = summarize_usage([rec("alpha", 1, 1)], PRICES)
        self.assertEqual(s.unknown_cost_models, ())
        self.assertEqual(s.unknown_cost_input_tokens, 0)
        self.assertEqual(s.unknown_cost_output_tokens, 0)

    def test_empty_price_table_makes_everything_unknown(self) -> None:
        s = summarize_usage([rec("alpha", 1, 1)], {})
        self.assertEqual(s.total_microdollars, 0)
        self.assertEqual(s.unknown_cost_models, ("alpha",))

    def test_unknown_model_ratio_still_reported(self) -> None:
        s = summarize_usage([rec("gamma", 4, 0, 1)], PRICES)
        self.assertEqual(s.models[0].cache_hit_ratio, Fraction(1, 4))


class TestEmptyAndOrdering(unittest.TestCase):
    def test_empty_records_gives_zero_summary(self) -> None:
        s = summarize_usage([], PRICES)
        self.assertEqual(s, TokenSummary())
        self.assertEqual(s.models, ())
        self.assertIsNone(s.cache_hit_ratio)

    def test_empty_records_and_empty_prices(self) -> None:
        self.assertEqual(summarize_usage([], {}), TokenSummary())

    def test_zero_token_record_is_counted(self) -> None:
        s = summarize_usage([rec("alpha", 0, 0)], PRICES)
        self.assertEqual(s.total_records, 1)
        self.assertEqual(s.models[0].cost_microdollars, 0)

    def test_models_sorted_by_name(self) -> None:
        s = summarize_usage(
            [rec("gamma", 1, 0), rec("alpha", 1, 0), rec("beta", 1, 0)], PRICES
        )
        self.assertEqual([m.model for m in s.models], ["alpha", "beta", "gamma"])

    def test_output_independent_of_input_order(self) -> None:
        a = [rec("gamma", 1, 2), rec("alpha", 3, 4, 1), rec("beta", 5, 6)]
        self.assertEqual(summarize_usage(a, PRICES), summarize_usage(list(reversed(a)), PRICES))

    def test_summary_is_frozen(self) -> None:
        s = summarize_usage([], PRICES)
        with self.assertRaises(FrozenInstanceError):
            s.total_microdollars = 1  # type: ignore[misc]


class TestSummarizeInvalidInput(unittest.TestCase):
    def test_none_records_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            summarize_usage(None, PRICES)  # type: ignore[arg-type]

    def test_string_records_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            summarize_usage("alpha", PRICES)  # type: ignore[arg-type]

    def test_bytes_records_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            summarize_usage(b"x", PRICES)  # type: ignore[arg-type]

    def test_single_mapping_records_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            summarize_usage({"model": "alpha"}, PRICES)  # type: ignore[arg-type]

    def test_non_iterable_records_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            summarize_usage(5, PRICES)  # type: ignore[arg-type]

    def test_none_prices_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            summarize_usage([], None)  # type: ignore[arg-type]

    def test_list_prices_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            summarize_usage([], [("alpha", PRICES["alpha"])])  # type: ignore[arg-type]

    def test_price_value_must_be_model_price(self) -> None:
        with self.assertRaises(TypeError):
            summarize_usage([], {"alpha": (1, 1)})  # type: ignore[dict-item]

    def test_price_value_none_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            summarize_usage([], {"alpha": None})  # type: ignore[dict-item]

    def test_price_key_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            summarize_usage([], {["alpha"]: PRICES["alpha"]})  # type: ignore[dict-item]

    def test_price_key_must_be_non_empty(self) -> None:
        with self.assertRaises(ValueError):
            summarize_usage([], {"": PRICES["alpha"]})

    def test_bad_record_in_middle_raises(self) -> None:
        with self.assertRaises(ValueError):
            summarize_usage([rec("alpha", 1, 1), {"model": "beta"}], PRICES)

    def test_none_item_in_records_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            summarize_usage([None], PRICES)  # type: ignore[list-item]

    def test_string_item_in_records_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            summarize_usage(["alpha"], PRICES)  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
