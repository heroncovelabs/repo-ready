import unittest
from fractions import Fraction

from repo_ready.d28c_token_meter_221 import (
    MeterReport,
    ModelPrice,
    ModelUsage,
    UsageRecord,
    aggregate_usage,
    parse_record,
)

PRICES = {
    "alpha": ModelPrice(input_per_mtok=3_000_000, cached_input_per_mtok=300_000, output_per_mtok=15_000_000),
    "beta": ModelPrice(input_per_mtok=150_000, cached_input_per_mtok=75_000, output_per_mtok=600_000),
}


class TestModelPrice(unittest.TestCase):
    def test_accepts_zero_prices(self) -> None:
        price = ModelPrice(0, 0, 0)
        self.assertEqual(price.output_per_mtok, 0)

    def test_rejects_negative_price(self) -> None:
        with self.assertRaisesRegex(ValueError, "cached_input_per_mtok"):
            ModelPrice(1, -1, 1)

    def test_rejects_non_int_price(self) -> None:
        for bad in (1.5, "3", True, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                ModelPrice(bad, 0, 0)  # type: ignore[arg-type]


class TestUsageRecord(unittest.TestCase):
    def test_defaults_cached_to_zero(self) -> None:
        self.assertEqual(UsageRecord("alpha", 10, 5).cached_input_tokens, 0)

    def test_allows_cached_equal_to_input(self) -> None:
        self.assertEqual(UsageRecord("alpha", 10, 0, cached_input_tokens=10).cached_input_tokens, 10)

    def test_rejects_cached_above_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "exceeds"):
            UsageRecord("alpha", 10, 0, cached_input_tokens=11)

    def test_rejects_negative_tokens(self) -> None:
        with self.assertRaisesRegex(ValueError, "output_tokens"):
            UsageRecord("alpha", 1, -1)

    def test_rejects_bool_and_float_tokens(self) -> None:
        for bad in (True, 1.0):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                UsageRecord("alpha", bad, 0)  # type: ignore[arg-type]

    def test_rejects_bad_model(self) -> None:
        with self.assertRaises(TypeError):
            UsageRecord(None, 1, 1)  # type: ignore[arg-type]
        for bad in ("", "   "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                UsageRecord(bad, 1, 1)


class TestParseRecord(unittest.TestCase):
    def test_parses_full_mapping(self) -> None:
        raw = {"model": "alpha", "input_tokens": 4, "output_tokens": 2, "cached_input_tokens": 1}
        self.assertEqual(parse_record(raw), UsageRecord("alpha", 4, 2, 1))

    def test_cached_is_optional(self) -> None:
        self.assertEqual(parse_record({"model": "alpha", "input_tokens": 4, "output_tokens": 2}).cached_input_tokens, 0)

    def test_rejects_missing_keys(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing keys: input_tokens, output_tokens"):
            parse_record({"model": "alpha"})

    def test_rejects_unknown_keys(self) -> None:
        raw = {"model": "alpha", "input_tokens": 1, "output_tokens": 1, "zeta": 0, "cost": 1}
        with self.assertRaisesRegex(ValueError, "unknown keys: cost, zeta"):
            parse_record(raw)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            parse_record([("model", "alpha")])  # type: ignore[arg-type]

    def test_rejects_bad_values(self) -> None:
        with self.assertRaises(TypeError):
            parse_record({"model": "alpha", "input_tokens": "1", "output_tokens": 1})


class TestAggregateUsage(unittest.TestCase):
    def test_empty_input(self) -> None:
        report = aggregate_usage([], PRICES)
        self.assertEqual(report, MeterReport(models=(), known_cost_microdollars=0, unknown_cost_models=()))
        self.assertEqual(report.records, 0)
        self.assertEqual(report.input_tokens, 0)
        self.assertIsNone(report.cache_hit_ratio)

    def test_single_priced_record(self) -> None:
        report = aggregate_usage([UsageRecord("alpha", 1_000_000, 1_000_000, 500_000)], PRICES)
        # 500k uncached * 3$/M + 500k cached * 0.3$/M + 1M output * 15$/M
        self.assertEqual(report.known_cost_microdollars, 1_500_000 + 150_000 + 15_000_000)
        self.assertEqual(report.models[0].cache_hit_ratio, Fraction(1, 2))

    def test_groups_and_sorts_models(self) -> None:
        records = [
            UsageRecord("beta", 100, 10, 50),
            {"model": "alpha", "input_tokens": 200, "output_tokens": 20},
            UsageRecord("beta", 300, 30, 150),
        ]
        report = aggregate_usage(records, PRICES)
        self.assertEqual([usage.model for usage in report.models], ["alpha", "beta"])
        beta = report.models[1]
        self.assertEqual(
            (beta.records, beta.input_tokens, beta.cached_input_tokens, beta.output_tokens),
            (2, 400, 200, 40),
        )
        self.assertEqual(report.records, 3)
        self.assertEqual(report.input_tokens, 600)
        self.assertEqual(report.cached_input_tokens, 200)
        self.assertEqual(report.output_tokens, 60)
        self.assertEqual(report.cache_hit_ratio, Fraction(1, 3))

    def test_order_independent(self) -> None:
        records = [UsageRecord("beta", 7, 3, 2), UsageRecord("alpha", 11, 5, 1), UsageRecord("beta", 9, 1, 9)]
        self.assertEqual(aggregate_usage(records, PRICES), aggregate_usage(list(reversed(records)), PRICES))

    def test_rounds_once_per_model_half_up(self) -> None:
        price = {"m": ModelPrice(1, 0, 0)}
        # Each call alone costs 0.25 microdollars and would round to 0, but the
        # aggregated 500_000 tokens cost exactly 0.5 and round half-up to 1.
        records = [UsageRecord("m", 250_000, 0), UsageRecord("m", 250_000, 0)]
        self.assertEqual(aggregate_usage(records, price).known_cost_microdollars, 1)
        self.assertEqual(aggregate_usage([UsageRecord("m", 499_999, 0)], price).known_cost_microdollars, 0)

    def test_exact_with_large_values(self) -> None:
        huge = 10**15
        price = {"m": ModelPrice(3_000_000, 0, 0)}
        report = aggregate_usage([UsageRecord("m", huge, 0)], price)
        self.assertEqual(report.known_cost_microdollars, 3 * huge)
        self.assertIsInstance(report.known_cost_microdollars, int)

    def test_zero_token_record(self) -> None:
        report = aggregate_usage([UsageRecord("alpha", 0, 0)], PRICES)
        self.assertEqual(report.models[0].cost_microdollars, 0)
        self.assertIsNone(report.models[0].cache_hit_ratio)

    def test_isolates_unknown_cost_models(self) -> None:
        records = [
            UsageRecord("zulu", 1_000, 1_000),
            UsageRecord("alpha", 1_000_000, 0),
            UsageRecord("mystery", 10, 10, 5),
        ]
        report = aggregate_usage(records, PRICES)
        self.assertEqual(report.unknown_cost_models, ("mystery", "zulu"))
        self.assertEqual(report.known_cost_microdollars, 3_000_000)
        self.assertEqual(
            report.models[1],
            ModelUsage("mystery", 1, 10, 5, 10, cost_microdollars=None),
        )
        self.assertEqual(report.input_tokens, 1_001_010)

    def test_no_prices_all_unknown(self) -> None:
        report = aggregate_usage([UsageRecord("alpha", 1, 1)], {})
        self.assertEqual(report.known_cost_microdollars, 0)
        self.assertEqual(report.unknown_cost_models, ("alpha",))

    def test_accepts_generator(self) -> None:
        report = aggregate_usage((UsageRecord("beta", n, 0) for n in range(3)), PRICES)
        self.assertEqual(report.models[0].records, 3)

    def test_malformed_record_reports_index(self) -> None:
        records = [UsageRecord("alpha", 1, 1), {"model": "alpha", "input_tokens": -1, "output_tokens": 0}]
        with self.assertRaisesRegex(ValueError, r"^record 1: input_tokens must be non-negative"):
            aggregate_usage(records, PRICES)

    def test_non_mapping_record_reports_index(self) -> None:
        with self.assertRaisesRegex(TypeError, r"^record 0: record must be a mapping"):
            aggregate_usage(["alpha"], PRICES)  # type: ignore[list-item]

    def test_rejects_bad_price_table(self) -> None:
        with self.assertRaisesRegex(TypeError, "ModelPrice"):
            aggregate_usage([], {"alpha": (1, 2, 3)})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            aggregate_usage([], {"": ModelPrice(0, 0, 0)})


if __name__ == "__main__":
    unittest.main()
