import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_token_meter_151 import (
    MeterReport,
    ModelPrice,
    TokenMeterError,
    UsageRecord,
    aggregate_usage,
    cost_micros,
    parse_record,
)

PRICES = {
    "alpha": ModelPrice(input_per_mtok=3_000_000, output_per_mtok=15_000_000, cached_input_per_mtok=300_000),
    "beta": ModelPrice(input_per_mtok=250_000, output_per_mtok=1_250_000),
}


class TestModelPrice(unittest.TestCase):
    def test_defaults_cached_rate_to_zero(self) -> None:
        self.assertEqual(ModelPrice(1, 2).cached_input_per_mtok, 0)

    def test_rejects_negative_and_non_int_rates(self) -> None:
        for bad in (-1, 1.5, "3", True, None):
            with self.subTest(bad=bad), self.assertRaises(TokenMeterError):
                ModelPrice(input_per_mtok=bad, output_per_mtok=0)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            PRICES["alpha"].input_per_mtok = 0  # type: ignore[misc]


class TestUsageRecord(unittest.TestCase):
    def test_accepts_zero_boundaries(self) -> None:
        record = UsageRecord("alpha", 0, 0)
        self.assertEqual(record.cached_input_tokens, 0)

    def test_cached_may_equal_input(self) -> None:
        self.assertEqual(UsageRecord("alpha", 5, 0, 5).cached_input_tokens, 5)

    def test_cached_exceeding_input_is_rejected(self) -> None:
        with self.assertRaisesRegex(TokenMeterError, "exceeds"):
            UsageRecord("alpha", 5, 0, 6)

    def test_rejects_bad_models(self) -> None:
        for bad in ("", "   ", " alpha", None, 7):
            with self.subTest(bad=bad), self.assertRaises(TokenMeterError):
                UsageRecord(bad, 1, 1)  # type: ignore[arg-type]

    def test_rejects_bad_counts(self) -> None:
        for bad in (-1, 2.0, False, "10"):
            with self.subTest(bad=bad), self.assertRaises(TokenMeterError):
                UsageRecord("alpha", bad, 1)  # type: ignore[arg-type]


class TestParseRecord(unittest.TestCase):
    def test_parses_minimal_mapping(self) -> None:
        record = parse_record({"model": "beta", "input_tokens": 10, "output_tokens": 2})
        self.assertEqual(record, UsageRecord("beta", 10, 2, 0))

    def test_parses_cached_tokens(self) -> None:
        raw = {"model": "beta", "input_tokens": 10, "output_tokens": 2, "cached_input_tokens": 4}
        self.assertEqual(parse_record(raw).cached_input_tokens, 4)

    def test_missing_keys_are_listed_sorted(self) -> None:
        with self.assertRaisesRegex(TokenMeterError, "missing keys: input_tokens, output_tokens"):
            parse_record({"model": "beta"})

    def test_unknown_keys_are_rejected(self) -> None:
        raw = {"model": "beta", "input_tokens": 1, "output_tokens": 1, "cost": 9}
        with self.assertRaisesRegex(TokenMeterError, "unknown keys: cost"):
            parse_record(raw)

    def test_non_mapping_is_rejected(self) -> None:
        with self.assertRaisesRegex(TokenMeterError, "must be a mapping"):
            parse_record(["beta", 1, 1])  # type: ignore[arg-type]


class TestCostMicros(unittest.TestCase):
    def test_exact_integer_cost(self) -> None:
        # 1M uncached input at $3 + 1M output at $15 = $18.
        self.assertEqual(cost_micros(PRICES["alpha"], 1_000_000, 0, 1_000_000), 18_000_000)

    def test_cached_tokens_use_cached_rate(self) -> None:
        # 600k uncached * 3 + 400k cached * 0.3 = 1.8 + 0.12 dollars.
        self.assertEqual(cost_micros(PRICES["alpha"], 1_000_000, 400_000, 0), 1_920_000)

    def test_rounds_half_up(self) -> None:
        price = ModelPrice(input_per_mtok=1, output_per_mtok=0)
        self.assertEqual(cost_micros(price, 499_999, 0, 0), 0)
        self.assertEqual(cost_micros(price, 500_000, 0, 0), 1)
        self.assertEqual(cost_micros(price, 1_499_999, 0, 0), 1)

    def test_large_values_stay_exact(self) -> None:
        huge = 10**15
        self.assertEqual(cost_micros(PRICES["alpha"], huge, 0, 0), huge * 3)


class TestAggregateUsage(unittest.TestCase):
    def test_empty_input(self) -> None:
        report = aggregate_usage([], PRICES)
        self.assertEqual(report, MeterReport(priced=(), unknown=()))
        self.assertEqual(report.total_cost_micros, 0)
        self.assertEqual(report.cache_hit_ratio, 0.0)
        self.assertEqual(report.unknown_models, ())

    def test_aggregates_per_model_sorted(self) -> None:
        records = [
            UsageRecord("beta", 2_000_000, 0, 0),
            {"model": "alpha", "input_tokens": 500_000, "output_tokens": 100_000, "cached_input_tokens": 250_000},
            UsageRecord("alpha", 500_000, 100_000, 250_000),
        ]
        report = aggregate_usage(records, PRICES)
        self.assertEqual([u.model for u in report.priced], ["alpha", "beta"])
        alpha, beta = report.priced
        self.assertEqual(
            (alpha.records, alpha.input_tokens, alpha.cached_input_tokens, alpha.output_tokens),
            (2, 1_000_000, 500_000, 200_000),
        )
        # 500k * 3 + 500k * 0.3 + 200k * 15 = 1.5 + 0.15 + 3.0 dollars.
        self.assertEqual(alpha.cost_micros, 4_650_000)
        self.assertEqual(alpha.cache_hit_ratio, 0.5)
        self.assertEqual(beta.cost_micros, 500_000)
        self.assertEqual(beta.cache_hit_ratio, 0.0)
        self.assertEqual(report.total_cost_micros, 5_150_000)
        self.assertAlmostEqual(report.cache_hit_ratio, 500_000 / 3_000_000)

    def test_rounds_once_per_model_not_per_record(self) -> None:
        price = {"tiny": ModelPrice(input_per_mtok=1, output_per_mtok=0)}
        records = [UsageRecord("tiny", 400_000, 0)] * 3
        self.assertEqual(aggregate_usage(records, price).total_cost_micros, 1)

    def test_unknown_models_are_isolated(self) -> None:
        records = [
            UsageRecord("zeta", 100, 10, 50),
            UsageRecord("beta", 1_000_000, 0),
            UsageRecord("gamma", 7, 3),
        ]
        report = aggregate_usage(records, PRICES)
        self.assertEqual(report.unknown_models, ("gamma", "zeta"))
        self.assertTrue(all(u.cost_micros is None for u in report.unknown))
        self.assertEqual([u.model for u in report.priced], ["beta"])
        self.assertEqual(report.total_cost_micros, 250_000)
        self.assertAlmostEqual(report.cache_hit_ratio, 50 / 1_000_107)

    def test_only_unknown_models(self) -> None:
        report = aggregate_usage([UsageRecord("gamma", 1, 1)], {})
        self.assertEqual(report.priced, ())
        self.assertEqual(report.total_cost_micros, 0)

    def test_output_is_independent_of_input_order(self) -> None:
        records = [UsageRecord(m, 10, 5, 2) for m in ("beta", "zeta", "alpha", "gamma")]
        forward = aggregate_usage(records, PRICES)
        backward = aggregate_usage(list(reversed(records)), PRICES)
        self.assertEqual(forward, backward)

    def test_accepts_generator(self) -> None:
        report = aggregate_usage((UsageRecord("beta", 4, 0) for _ in range(3)), PRICES)
        self.assertEqual(report.priced[0].records, 3)

    def test_malformed_record_reports_index(self) -> None:
        records = [UsageRecord("beta", 1, 1), {"model": "beta", "input_tokens": -1, "output_tokens": 0}]
        with self.assertRaisesRegex(TokenMeterError, r"^record 1: input_tokens must be >= 0"):
            aggregate_usage(records, PRICES)

    def test_non_mapping_record_is_rejected(self) -> None:
        with self.assertRaisesRegex(TokenMeterError, "record 0: record must be a mapping"):
            aggregate_usage([42], PRICES)  # type: ignore[list-item]

    def test_invalid_price_table_is_rejected(self) -> None:
        with self.assertRaisesRegex(TokenMeterError, "must be a ModelPrice"):
            aggregate_usage([], {"alpha": 3})  # type: ignore[dict-item]
        with self.assertRaises(TokenMeterError):
            aggregate_usage([], {"": PRICES["alpha"]})

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(TokenMeterError, ValueError))


if __name__ == "__main__":
    unittest.main()
