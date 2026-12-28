import unittest

from repo_ready.d28c_token_meter_241 import (
    ModelPrice,
    ModelUsage,
    TokenMeterError,
    UsageRecord,
    UsageReport,
    aggregate_usage,
    parse_record,
)

PRICES = {
    "alpha": ModelPrice(
        input_micro_usd_per_mtok=3_000_000,
        output_micro_usd_per_mtok=15_000_000,
        cached_input_micro_usd_per_mtok=300_000,
    ),
    "beta": ModelPrice(
        input_micro_usd_per_mtok=250_000,
        output_micro_usd_per_mtok=1_250_000,
        cached_input_micro_usd_per_mtok=25_000,
    ),
}


class TestUsageRecord(unittest.TestCase):
    def test_defaults_cached_to_zero(self) -> None:
        record = UsageRecord("alpha", 10, 5)
        self.assertEqual(record.cached_input_tokens, 0)

    def test_accepts_zero_counts_and_full_cache(self) -> None:
        UsageRecord("alpha", 0, 0, 0)
        UsageRecord("alpha", 7, 0, 7)

    def test_rejects_invalid_counts(self) -> None:
        for bad in (-1, True, 1.0, "1", None):
            with self.subTest(bad=bad):
                with self.assertRaises(TokenMeterError):
                    UsageRecord("alpha", bad, 0)  # type: ignore[arg-type]
                with self.assertRaises(TokenMeterError):
                    UsageRecord("alpha", 0, bad)  # type: ignore[arg-type]
                with self.assertRaises(TokenMeterError):
                    UsageRecord("alpha", 5, 0, bad)  # type: ignore[arg-type]

    def test_rejects_cached_above_input(self) -> None:
        with self.assertRaisesRegex(TokenMeterError, "exceeds input_tokens"):
            UsageRecord("alpha", 4, 0, 5)

    def test_rejects_invalid_model(self) -> None:
        for bad in ("", " alpha", "alpha\n", None, 3):
            with self.subTest(bad=bad):
                with self.assertRaises(TokenMeterError):
                    UsageRecord(bad, 1, 1)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(TokenMeterError, ValueError))


class TestModelPrice(unittest.TestCase):
    def test_rejects_invalid_rates(self) -> None:
        for bad in (-1, False, 0.5):
            with self.subTest(bad=bad):
                with self.assertRaises(TokenMeterError):
                    ModelPrice(bad, 0, 0)  # type: ignore[arg-type]
                with self.assertRaises(TokenMeterError):
                    ModelPrice(0, bad, 0)  # type: ignore[arg-type]
                with self.assertRaises(TokenMeterError):
                    ModelPrice(0, 0, bad)  # type: ignore[arg-type]


class TestParseRecord(unittest.TestCase):
    def test_parses_full_and_minimal_mappings(self) -> None:
        self.assertEqual(
            parse_record(
                {
                    "model": "beta",
                    "input_tokens": 9,
                    "output_tokens": 2,
                    "cached_input_tokens": 3,
                }
            ),
            UsageRecord("beta", 9, 2, 3),
        )
        self.assertEqual(
            parse_record({"model": "beta", "input_tokens": 1, "output_tokens": 0}),
            UsageRecord("beta", 1, 0, 0),
        )

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaisesRegex(TokenMeterError, "must be a mapping"):
            parse_record(["model"])  # type: ignore[arg-type]

    def test_rejects_unknown_fields(self) -> None:
        with self.assertRaisesRegex(TokenMeterError, "unknown fields: cost, extra"):
            parse_record(
                {
                    "model": "beta",
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "extra": 1,
                    "cost": 2,
                }
            )

    def test_rejects_missing_fields(self) -> None:
        with self.assertRaisesRegex(
            TokenMeterError, "missing fields: input_tokens, output_tokens"
        ):
            parse_record({"model": "beta"})

    def test_rejects_invalid_values(self) -> None:
        with self.assertRaises(TokenMeterError):
            parse_record({"model": "beta", "input_tokens": "1", "output_tokens": 0})


class TestAggregateUsage(unittest.TestCase):
    def test_empty_input(self) -> None:
        report = aggregate_usage([], PRICES)
        self.assertEqual(
            report,
            UsageReport(
                models=(),
                record_count=0,
                input_tokens=0,
                output_tokens=0,
                cached_input_tokens=0,
                priced_cost_micro_usd=0,
                unknown_cost_models=(),
            ),
        )
        self.assertEqual(report.cache_hit_ratio, 0.0)

    def test_happy_path_totals(self) -> None:
        records = [
            UsageRecord("alpha", 1_000_000, 100_000, 400_000),
            {"model": "beta", "input_tokens": 2_000_000, "output_tokens": 0},
            UsageRecord("alpha", 0, 200_000),
        ]
        report = aggregate_usage(records, PRICES)
        # alpha: 600k * 3.00 + 400k * 0.30 + 300k * 15.00 dollars per Mtok
        alpha = ModelUsage("alpha", 2, 1_000_000, 300_000, 400_000, 6_420_000)
        beta = ModelUsage("beta", 1, 2_000_000, 0, 0, 500_000)
        self.assertEqual(report.models, (alpha, beta))
        self.assertEqual(report.record_count, 3)
        self.assertEqual(report.input_tokens, 3_000_000)
        self.assertEqual(report.output_tokens, 300_000)
        self.assertEqual(report.cached_input_tokens, 400_000)
        self.assertEqual(report.priced_cost_micro_usd, 6_920_000)
        self.assertEqual(report.unknown_cost_models, ())
        self.assertAlmostEqual(alpha.cache_hit_ratio, 0.4)
        self.assertEqual(beta.cache_hit_ratio, 0.0)
        self.assertAlmostEqual(report.cache_hit_ratio, 400_000 / 3_000_000)

    def test_costs_are_exact_integers_rounded_once(self) -> None:
        # Each record costs 0.25 micro_usd; rounding per record would give 0.
        records = [UsageRecord("beta", 1, 0)] * 4
        report = aggregate_usage(records, PRICES)
        self.assertEqual(report.models[0].cost_micro_usd, 1)
        self.assertIsInstance(report.priced_cost_micro_usd, int)
        self.assertEqual(report.priced_cost_micro_usd, 1)

    def test_rounds_half_up(self) -> None:
        prices = {"m": ModelPrice(500_000, 0, 0), "n": ModelPrice(499_999, 0, 0)}
        report = aggregate_usage(
            [UsageRecord("m", 1, 0), UsageRecord("n", 1, 0)], prices
        )
        self.assertEqual([u.cost_micro_usd for u in report.models], [1, 0])
        # The total is rounded from the exact sum (999_999 / 1_000_000).
        self.assertEqual(report.priced_cost_micro_usd, 1)

    def test_large_values_stay_exact(self) -> None:
        big = 10**18
        prices = {"m": ModelPrice(1_000_001, 0, 0)}
        report = aggregate_usage([UsageRecord("m", big, 0)], prices)
        self.assertEqual(report.priced_cost_micro_usd, big + big // 1_000_000)

    def test_unknown_cost_models_are_isolated(self) -> None:
        records = [
            UsageRecord("zeta", 500, 50, 100),
            UsageRecord("alpha", 1_000_000, 0),
            UsageRecord("gamma", 10, 1),
            UsageRecord("zeta", 500, 50, 400),
        ]
        report = aggregate_usage(records, PRICES)
        self.assertEqual(report.unknown_cost_models, ("gamma", "zeta"))
        self.assertEqual(report.priced_cost_micro_usd, 3_000_000)
        zeta = report.models[-1]
        self.assertEqual(zeta, ModelUsage("zeta", 2, 1_000, 100, 500, None))
        self.assertAlmostEqual(zeta.cache_hit_ratio, 0.5)
        self.assertEqual(report.input_tokens, 1_001_010)

    def test_all_unknown_models(self) -> None:
        report = aggregate_usage([UsageRecord("alpha", 5, 5)], {})
        self.assertEqual(report.priced_cost_micro_usd, 0)
        self.assertEqual(report.unknown_cost_models, ("alpha",))
        self.assertIsNone(report.models[0].cost_micro_usd)

    def test_output_is_independent_of_record_order(self) -> None:
        records = [
            UsageRecord("beta", 3, 1, 1),
            UsageRecord("gamma", 2, 2),
            UsageRecord("alpha", 7, 0, 7),
            UsageRecord("beta", 11, 4),
        ]
        forward = aggregate_usage(records, PRICES)
        backward = aggregate_usage(list(reversed(records)), PRICES)
        self.assertEqual(forward, backward)
        self.assertEqual(
            [u.model for u in forward.models], ["alpha", "beta", "gamma"]
        )

    def test_accepts_generator(self) -> None:
        report = aggregate_usage((UsageRecord("beta", n, 0) for n in range(3)), PRICES)
        self.assertEqual(report.record_count, 3)
        self.assertEqual(report.input_tokens, 3)

    def test_malformed_record_reports_index(self) -> None:
        records = [
            UsageRecord("alpha", 1, 1),
            {"model": "alpha", "input_tokens": -1, "output_tokens": 0},
        ]
        with self.assertRaisesRegex(TokenMeterError, r"^record 1: input_tokens"):
            aggregate_usage(records, PRICES)

    def test_non_mapping_record_rejected(self) -> None:
        with self.assertRaisesRegex(TokenMeterError, r"^record 0: record must be"):
            aggregate_usage([("alpha", 1, 1)], PRICES)  # type: ignore[list-item]

    def test_rejects_non_iterable_record_containers(self) -> None:
        for bad in ("alpha", b"alpha", {"model": "alpha"}):
            with self.subTest(bad=bad):
                with self.assertRaises(TokenMeterError):
                    aggregate_usage(bad, PRICES)  # type: ignore[arg-type]

    def test_rejects_invalid_price_tables(self) -> None:
        bad_tables = (
            [("alpha", PRICES["alpha"])],
            {"": PRICES["alpha"]},
            {"alpha": (1, 2, 3)},
        )
        for bad in bad_tables:
            with self.subTest(bad=bad):
                with self.assertRaises(TokenMeterError):
                    aggregate_usage([], bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
