import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_token_meter_231 import (
    ModelPrice,
    ModelUsage,
    TokenMeterReport,
    meter_token_usage,
)

PRICES = {
    "large": ModelPrice(input_per_mtok=3_000_000, cached_input_per_mtok=300_000, output_per_mtok=15_000_000),
    "small": ModelPrice(input_per_mtok=250_000, cached_input_per_mtok=25_000, output_per_mtok=1_250_000),
}


class TestMeterTokenUsage(unittest.TestCase):
    def test_aggregates_per_model_with_exact_costs(self) -> None:
        records = [
            {"model": "large", "input_tokens": 1_000, "cached_input_tokens": 400, "output_tokens": 200},
            {"model": "large", "input_tokens": 3_000, "cached_input_tokens": 600, "output_tokens": 800},
            {"model": "small", "input_tokens": 2_000, "output_tokens": 100},
        ]
        report = meter_token_usage(records, prices=PRICES)
        self.assertEqual(
            report.models,
            (
                # (3000 * 3_000_000 + 1000 * 300_000 + 1000 * 15_000_000) / 1e6
                ModelUsage("large", 2, 4_000, 1_000, 1_000, 24_300),
                # (2000 * 250_000 + 100 * 1_250_000) / 1e6
                ModelUsage("small", 1, 2_000, 0, 100, 625),
            ),
        )
        self.assertEqual(report.total_cost_microdollars, 24_925)
        self.assertEqual(report.unknown_cost_models, ())
        self.assertEqual(report.record_count, 3)
        self.assertEqual(
            (report.input_tokens, report.cached_input_tokens, report.output_tokens),
            (6_000, 1_000, 1_100),
        )

    def test_cache_hit_ratios(self) -> None:
        records = [
            {"model": "large", "input_tokens": 400, "cached_input_tokens": 100, "output_tokens": 0},
            {"model": "small", "input_tokens": 600, "cached_input_tokens": 600, "output_tokens": 0},
        ]
        report = meter_token_usage(records, prices=PRICES)
        self.assertEqual([m.cache_hit_ratio for m in report.models], [0.25, 1.0])
        self.assertEqual(report.cache_hit_ratio, 0.7)

    def test_cache_hit_ratio_without_input_is_zero(self) -> None:
        report = meter_token_usage([{"model": "large", "input_tokens": 0, "output_tokens": 5}], prices=PRICES)
        self.assertEqual(report.models[0].cache_hit_ratio, 0.0)
        self.assertEqual(report.cache_hit_ratio, 0.0)

    def test_unknown_models_are_isolated(self) -> None:
        records = [
            {"model": "mystery", "input_tokens": 10_000, "output_tokens": 10_000},
            {"model": "small", "input_tokens": 4_000, "output_tokens": 0},
            {"model": "another", "input_tokens": 1, "output_tokens": 1},
        ]
        report = meter_token_usage(records, prices=PRICES)
        self.assertEqual(report.unknown_cost_models, ("another", "mystery"))
        self.assertEqual(report.total_cost_microdollars, 1_000)
        self.assertEqual(
            {m.model: m.cost_microdollars for m in report.models},
            {"another": None, "mystery": None, "small": 1_000},
        )
        self.assertEqual(report.input_tokens, 14_001)

    def test_rounds_half_up_once_per_model(self) -> None:
        prices = {"tiny": ModelPrice(input_per_mtok=1, cached_input_per_mtok=0, output_per_mtok=0)}
        just_below = meter_token_usage(
            [{"model": "tiny", "input_tokens": 499_999, "output_tokens": 0}], prices=prices
        )
        half = meter_token_usage(
            [{"model": "tiny", "input_tokens": 250_000, "output_tokens": 0}] * 2, prices=prices
        )
        self.assertEqual(just_below.total_cost_microdollars, 0)
        self.assertEqual(half.total_cost_microdollars, 1)

    def test_large_totals_stay_exact(self) -> None:
        records = [{"model": "large", "input_tokens": 10**12, "output_tokens": 10**12}] * 3
        report = meter_token_usage(records, prices=PRICES)
        self.assertEqual(report.total_cost_microdollars, 3 * (3_000_000 + 15_000_000) * 10**6)

    def test_empty_input(self) -> None:
        report = meter_token_usage([], prices=PRICES)
        self.assertEqual(report, TokenMeterReport(models=(), total_cost_microdollars=0, unknown_cost_models=()))
        self.assertEqual(report.record_count, 0)
        self.assertEqual(report.cache_hit_ratio, 0.0)

    def test_empty_price_table_marks_everything_unknown(self) -> None:
        report = meter_token_usage([{"model": "large", "input_tokens": 1, "output_tokens": 1}], prices={})
        self.assertEqual(report.unknown_cost_models, ("large",))
        self.assertEqual(report.total_cost_microdollars, 0)

    def test_order_independent_of_input_order(self) -> None:
        records = [
            {"model": "small", "input_tokens": 5, "output_tokens": 1},
            {"model": "zeta", "input_tokens": 2, "output_tokens": 2},
            {"model": "large", "input_tokens": 7, "cached_input_tokens": 3, "output_tokens": 4},
        ]
        forward = meter_token_usage(records, prices=PRICES)
        backward = meter_token_usage(list(reversed(records)), prices=PRICES)
        self.assertEqual(forward, backward)
        self.assertEqual([m.model for m in forward.models], ["large", "small", "zeta"])

    def test_accepts_generator_and_strips_model_names(self) -> None:
        records = ({"model": name, "input_tokens": 1, "output_tokens": 0} for name in (" small ", "small"))
        (usage,) = meter_token_usage(records, prices=PRICES).models
        self.assertEqual((usage.model, usage.record_count), ("small", 2))

    def test_prices_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            meter_token_usage([], PRICES)  # type: ignore[misc]

    def test_malformed_records_raise(self) -> None:
        for record in (
            "large",
            None,
            {"input_tokens": 1, "output_tokens": 1},
            {"model": "", "input_tokens": 1, "output_tokens": 1},
            {"model": "  ", "input_tokens": 1, "output_tokens": 1},
            {"model": 7, "input_tokens": 1, "output_tokens": 1},
            {"model": "large", "output_tokens": 1},
            {"model": "large", "input_tokens": 1},
            {"model": "large", "input_tokens": -1, "output_tokens": 1},
            {"model": "large", "input_tokens": 1, "output_tokens": -1},
            {"model": "large", "input_tokens": 1.0, "output_tokens": 1},
            {"model": "large", "input_tokens": "1", "output_tokens": 1},
            {"model": "large", "input_tokens": True, "output_tokens": 1},
            {"model": "large", "input_tokens": 1, "output_tokens": 1, "cached_input_tokens": -1},
            {"model": "large", "input_tokens": 1, "output_tokens": 1, "cached_input_tokens": None},
            {"model": "large", "input_tokens": 1, "output_tokens": 1, "cached_input_tokens": 2},
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                meter_token_usage([record], prices=PRICES)  # type: ignore[list-item]

    def test_error_names_record_index(self) -> None:
        records = [
            {"model": "large", "input_tokens": 1, "output_tokens": 1},
            {"model": "large", "input_tokens": 1, "output_tokens": 1, "cached_input_tokens": 5},
        ]
        with self.assertRaisesRegex(ValueError, r"record 1: cached_input_tokens exceeds input_tokens"):
            meter_token_usage(records, prices=PRICES)

    def test_invalid_price_table_raises(self) -> None:
        price = PRICES["large"]
        for prices in ([("large", price)], {"": price}, {3: price}, {"large": (1, 2, 3)}):
            with self.subTest(prices=prices), self.assertRaises(ValueError):
                meter_token_usage([], prices=prices)  # type: ignore[arg-type]

    def test_results_are_frozen(self) -> None:
        report = meter_token_usage([{"model": "large", "input_tokens": 1, "output_tokens": 1}], prices=PRICES)
        with self.assertRaises(FrozenInstanceError):
            report.total_cost_microdollars = 0  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            report.models[0].cost_microdollars = 0  # type: ignore[misc]


class TestModelPrice(unittest.TestCase):
    def test_cost_microdollars(self) -> None:
        price = ModelPrice(input_per_mtok=2_000_000, cached_input_per_mtok=500_000, output_per_mtok=8_000_000)
        # (500_000 * 2 + 500_000 * 0.5 + 250_000 * 8) microdollars
        self.assertEqual(price.cost_microdollars(1_000_000, 500_000, 250_000), 3_250_000)

    def test_zero_prices_allowed(self) -> None:
        self.assertEqual(ModelPrice(0, 0, 0).cost_microdollars(10, 5, 10), 0)

    def test_invalid_prices_raise(self) -> None:
        for args in ((-1, 0, 0), (0, -1, 0), (0, 0, -1), (1.5, 0, 0), (True, 0, 0), ("1", 0, 0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                ModelPrice(*args)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
