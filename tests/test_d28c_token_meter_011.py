import dataclasses
import unittest

from repo_ready.d28c_token_meter_011 import (
    ModelPrice,
    ModelUsage,
    TokenMeterReport,
    aggregate_token_usage,
)

PRICES = {
    "alpha": ModelPrice(input_per_mtok=1_000_000, output_per_mtok=2_000_000,
                        cached_input_per_mtok=100_000),
    "beta": ModelPrice(input_per_mtok=3, output_per_mtok=5),
}


def rec(model="alpha", inp=0, out=0, cached=None):
    r = {"model": model, "input_tokens": inp, "output_tokens": out}
    if cached is not None:
        r["cached_input_tokens"] = cached
    return r


class TestModelPrice(unittest.TestCase):
    def test_cached_price_defaults_to_input_price(self) -> None:
        self.assertEqual(ModelPrice(7, 9).effective_cached_per_mtok, 7)

    def test_explicit_cached_price_is_used(self) -> None:
        self.assertEqual(ModelPrice(7, 9, 2).effective_cached_per_mtok, 2)

    def test_zero_prices_are_allowed(self) -> None:
        self.assertEqual(ModelPrice(0, 0, 0).input_per_mtok, 0)

    def test_input_price_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            ModelPrice(1.5, 1)

    def test_output_price_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            ModelPrice(1, "2")

    def test_cached_price_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            ModelPrice(1, 1, 1.0)

    def test_bool_price_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            ModelPrice(True, 1)

    def test_negative_price_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ModelPrice(-1, 1)

    def test_negative_cached_price_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ModelPrice(1, 1, -1)

    def test_huge_price_is_exact(self) -> None:
        big = 10 ** 400
        report = aggregate_token_usage([rec("x", 1_000_000)], {"x": ModelPrice(big, 0)})
        self.assertEqual(report.total_microdollars, big)


class TestAggregateHappyPath(unittest.TestCase):
    def test_exact_integer_cost(self) -> None:
        # 1_000_000 input at 1e6/Mtok = 1_000_000 microdollars
        # 500_000 output at 2e6/Mtok = 1_000_000 microdollars
        report = aggregate_token_usage(
            [rec("alpha", 1_000_000, 500_000)], PRICES
        )
        self.assertEqual(report.models[0].cost_microdollars, 2_000_000)
        self.assertEqual(report.total_microdollars, 2_000_000)

    def test_cached_tokens_billed_at_cached_price(self) -> None:
        # 1_000_000 input, 400_000 cached: 600_000*1e6 + 400_000*1e5 = 640e9 / 1e6
        report = aggregate_token_usage(
            [rec("alpha", 1_000_000, 0, cached=400_000)], PRICES
        )
        self.assertEqual(report.models[0].cost_microdollars, 640_000)

    def test_cached_defaults_to_input_price_when_unset(self) -> None:
        prices = {"m": ModelPrice(10, 0)}
        report = aggregate_token_usage([rec("m", 1_000_000, cached=500_000)], prices)
        self.assertEqual(report.models[0].cost_microdollars, 10)

    def test_rounds_half_up_once_per_model(self) -> None:
        prices = {"m": ModelPrice(1, 0)}
        # 500_000 tokens at 1 per Mtok = 0.5 -> 1
        self.assertEqual(
            aggregate_token_usage([rec("m", 500_000)], prices).total_microdollars, 1
        )
        # 499_999 tokens -> 0.499999 -> 0
        self.assertEqual(
            aggregate_token_usage([rec("m", 499_999)], prices).total_microdollars, 0
        )

    def test_rounding_happens_after_summing_records(self) -> None:
        prices = {"m": ModelPrice(1, 0)}
        records = [rec("m", 400_000), rec("m", 400_000)]
        # each record alone rounds to 0; the sum 800_000 rounds to 1
        report = aggregate_token_usage(records, prices)
        self.assertEqual(report.total_microdollars, 1)
        self.assertEqual(report.models[0].records, 2)

    def test_records_of_same_model_are_summed(self) -> None:
        report = aggregate_token_usage(
            [rec("beta", 10, 1), rec("beta", 20, 2, cached=5)], PRICES
        )
        m = report.models[0]
        self.assertEqual(m.input_tokens, 30)
        self.assertEqual(m.output_tokens, 3)
        self.assertEqual(m.cached_input_tokens, 5)
        self.assertEqual(m.records, 2)

    def test_total_is_sum_of_model_costs(self) -> None:
        report = aggregate_token_usage(
            [rec("alpha", 1_000_000), rec("beta", 1_000_000)], PRICES
        )
        self.assertEqual(report.total_microdollars, 1_000_000 + 3)

    def test_returns_frozen_report_types(self) -> None:
        report = aggregate_token_usage([rec("beta", 1)], PRICES)
        self.assertIsInstance(report, TokenMeterReport)
        self.assertIsInstance(report.models[0], ModelUsage)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.total_microdollars = 0  # type: ignore[misc]

    def test_accepts_generator_of_records(self) -> None:
        gen = (rec("beta", i) for i in range(3))
        report = aggregate_token_usage(gen, PRICES)
        self.assertEqual(report.models[0].input_tokens, 3)

    def test_accepts_mapping_price_table_and_empty_records_list(self) -> None:
        report = aggregate_token_usage([], PRICES)
        self.assertEqual(report.models, ())
        self.assertEqual(report.total_microdollars, 0)

    def test_huge_token_counts_are_exact(self) -> None:
        huge = 10 ** 30
        report = aggregate_token_usage([rec("beta", huge, huge)], PRICES)
        self.assertEqual(report.total_microdollars, (3 * huge + 5 * huge + 500_000) // 1_000_000)


class TestCacheHitRatio(unittest.TestCase):
    def test_per_model_ratio(self) -> None:
        report = aggregate_token_usage([rec("beta", 4, 0, cached=1)], PRICES)
        self.assertEqual(report.models[0].cache_hit_ratio, 0.25)

    def test_overall_ratio_is_weighted_by_tokens(self) -> None:
        report = aggregate_token_usage(
            [rec("alpha", 10, 0, cached=10), rec("beta", 30, 0, cached=0)], PRICES
        )
        self.assertEqual(report.cache_hit_ratio, 0.25)

    def test_ratio_is_none_without_input_tokens(self) -> None:
        report = aggregate_token_usage([rec("beta", 0, 9)], PRICES)
        self.assertIsNone(report.models[0].cache_hit_ratio)
        self.assertIsNone(report.cache_hit_ratio)

    def test_full_cache_hit_is_one(self) -> None:
        report = aggregate_token_usage([rec("beta", 7, cached=7)], PRICES)
        self.assertEqual(report.cache_hit_ratio, 1.0)

    def test_zero_cache_hit_is_zero(self) -> None:
        report = aggregate_token_usage([rec("beta", 7)], PRICES)
        self.assertEqual(report.cache_hit_ratio, 0.0)


class TestUnknownCostIsolation(unittest.TestCase):
    def test_unpriced_model_has_no_cost_and_is_excluded_from_total(self) -> None:
        report = aggregate_token_usage(
            [rec("alpha", 1_000_000), rec("ghost", 9_999_999, 9_999_999)], PRICES
        )
        by_name = {m.model: m for m in report.models}
        self.assertIsNone(by_name["ghost"].cost_microdollars)
        self.assertFalse(by_name["ghost"].priced)
        self.assertEqual(report.total_microdollars, 1_000_000)

    def test_unpriced_models_listed_sorted(self) -> None:
        report = aggregate_token_usage(
            [rec("zeta", 1), rec("gamma", 1), rec("alpha", 1)], PRICES
        )
        self.assertEqual(report.unpriced_models, ("gamma", "zeta"))

    def test_unpriced_tokens_still_counted_in_ratio(self) -> None:
        report = aggregate_token_usage([rec("ghost", 4, cached=2)], PRICES)
        self.assertEqual(report.models[0].cache_hit_ratio, 0.5)
        self.assertEqual(report.cache_hit_ratio, 0.5)

    def test_priced_model_is_priced(self) -> None:
        report = aggregate_token_usage([rec("beta", 1)], PRICES)
        self.assertTrue(report.models[0].priced)
        self.assertEqual(report.unpriced_models, ())

    def test_all_unpriced_gives_zero_total(self) -> None:
        report = aggregate_token_usage([rec("ghost", 100)], {})
        self.assertEqual(report.total_microdollars, 0)
        self.assertEqual(report.unpriced_models, ("ghost",))


class TestDeterministicOrdering(unittest.TestCase):
    def test_models_sorted_by_name(self) -> None:
        report = aggregate_token_usage(
            [rec("beta", 1), rec("alpha", 1), rec("ghost", 1)], PRICES
        )
        self.assertEqual([m.model for m in report.models], ["alpha", "beta", "ghost"])

    def test_output_independent_of_record_order(self) -> None:
        a = [rec("beta", 5, 1), rec("alpha", 3, 2, cached=1), rec("ghost", 9)]
        self.assertEqual(
            aggregate_token_usage(a, PRICES),
            aggregate_token_usage(list(reversed(a)), PRICES),
        )

    def test_sorting_is_by_codepoint(self) -> None:
        report = aggregate_token_usage([rec("b"), rec("B"), rec("a")], {})
        self.assertEqual([m.model for m in report.models], ["B", "a", "b"])


class TestEmptyInput(unittest.TestCase):
    def test_empty_records_empty_prices(self) -> None:
        report = aggregate_token_usage([], {})
        self.assertEqual(report, TokenMeterReport())

    def test_zero_token_record_is_reported(self) -> None:
        report = aggregate_token_usage([rec("beta", 0, 0)], PRICES)
        self.assertEqual(report.models[0].records, 1)
        self.assertEqual(report.models[0].cost_microdollars, 0)
        self.assertIsNone(report.cache_hit_ratio)

    def test_model_usage_type_is_immutable(self) -> None:
        usage = aggregate_token_usage([rec("beta", 1)], PRICES).models[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            usage.records = 9  # type: ignore[misc]


class TestInvalidArguments(unittest.TestCase):
    def test_records_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_token_usage(None, PRICES)  # type: ignore[arg-type]

    def test_records_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_token_usage("abc", PRICES)  # type: ignore[arg-type]

    def test_records_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_token_usage(b"abc", PRICES)  # type: ignore[arg-type]

    def test_records_mapping_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_token_usage(rec("beta", 1), PRICES)  # type: ignore[arg-type]

    def test_prices_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_token_usage([], None)  # type: ignore[arg-type]

    def test_prices_must_be_mapping_not_list(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_token_usage([], [("beta", PRICES["beta"])])  # type: ignore[arg-type]

    def test_price_value_must_be_model_price(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_token_usage([], {"beta": (3, 5)})  # type: ignore[dict-item]

    def test_price_key_must_be_nonempty_str(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_token_usage([], {1: ModelPrice(1, 1)})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            aggregate_token_usage([], {" ": ModelPrice(1, 1)})

    def test_record_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_token_usage(["beta"], PRICES)  # type: ignore[list-item]

    def test_record_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_token_usage([["beta", 1, 1]], PRICES)  # type: ignore[list-item]

    def test_missing_model_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_token_usage([{"input_tokens": 1, "output_tokens": 1}], PRICES)

    def test_missing_input_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_token_usage([{"model": "beta", "output_tokens": 1}], PRICES)

    def test_missing_output_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_token_usage([{"model": "beta", "input_tokens": 1}], PRICES)

    def test_unknown_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_token_usage([{**rec("beta", 1), "currency": "usd"}], PRICES)

    def test_non_string_unknown_key_rejected(self) -> None:
        bad = {**rec("beta", 1), 5: "x"}
        with self.assertRaises(ValueError):
            aggregate_token_usage([bad], PRICES)

    def test_model_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_token_usage([rec(["beta"], 1)], PRICES)

    def test_model_must_be_nonempty(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_token_usage([rec("  ", 1)], PRICES)

    def test_model_empty_string_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_token_usage([rec("", 1)], PRICES)

    def test_input_must_be_int_not_float(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_token_usage([rec("beta", 1.0)], PRICES)

    def test_input_must_be_int_not_str(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_token_usage([rec("beta", "1")], PRICES)

    def test_input_must_be_int_not_bool(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_token_usage([rec("beta", True)], PRICES)

    def test_input_must_be_int_not_none(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_token_usage([rec("beta", None)], PRICES)

    def test_output_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_token_usage([rec("beta", 1, 2.0)], PRICES)

    def test_cached_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_token_usage([rec("beta", 1, cached="0")], PRICES)

    def test_cached_none_is_rejected_not_defaulted(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_token_usage(
                [{"model": "beta", "input_tokens": 1, "output_tokens": 0,
                  "cached_input_tokens": None}],
                PRICES,
            )

    def test_negative_input_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_token_usage([rec("beta", -1)], PRICES)

    def test_negative_output_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_token_usage([rec("beta", 1, -1)], PRICES)

    def test_negative_cached_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_token_usage([rec("beta", 1, cached=-1)], PRICES)

    def test_cached_above_input_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_token_usage([rec("beta", 1, cached=2)], PRICES)

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 2"):
            aggregate_token_usage([rec("beta", 1), rec("beta", 1), rec("beta", -1)], PRICES)

    def test_bad_record_after_good_ones_fails_whole_call(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_token_usage([rec("beta", 1), 42], PRICES)  # type: ignore[list-item]


class TestModelUsageDataclass(unittest.TestCase):
    def test_priced_property_false_when_cost_none(self) -> None:
        usage = ModelUsage("x", 1, 0, 0, 0, None, None)
        self.assertFalse(usage.priced)

    def test_priced_property_true_when_cost_set(self) -> None:
        usage = ModelUsage("x", 1, 0, 0, 0, 0, None)
        self.assertTrue(usage.priced)


if __name__ == "__main__":
    unittest.main()
