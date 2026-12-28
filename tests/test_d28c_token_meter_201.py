import unittest

from repo_ready.d28c_token_meter_201 import (
    ModelPrice,
    ModelUsage,
    TokenMeterError,
    UsageRecord,
    UsageReport,
    aggregate_usage,
    parse_record,
)

PRICES = {
    "alpha": ModelPrice(input_rate=3_000_000, output_rate=15_000_000, cached_input_rate=300_000),
    "beta": ModelPrice(input_rate=1, output_rate=1),
}


class UsageRecordTests(unittest.TestCase):
    def test_defaults_cached_to_zero(self):
        record = UsageRecord("alpha", 10, 5)
        self.assertEqual(record.cached_input_tokens, 0)

    def test_accepts_zero_counts(self):
        record = UsageRecord("alpha", 0, 0, 0)
        self.assertEqual((record.input_tokens, record.output_tokens), (0, 0))

    def test_cached_equal_to_input_is_allowed(self):
        self.assertEqual(UsageRecord("alpha", 7, 0, 7).cached_input_tokens, 7)

    def test_rejects_cached_above_input(self):
        with self.assertRaisesRegex(TokenMeterError, "exceeds"):
            UsageRecord("alpha", 7, 0, 8)

    def test_rejects_negative_counts(self):
        for kwargs in (
            {"input_tokens": -1, "output_tokens": 0},
            {"input_tokens": 0, "output_tokens": -1},
            {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(TokenMeterError, "non-negative"):
                UsageRecord("alpha", **kwargs)

    def test_rejects_non_int_counts(self):
        for bad in (1.0, "3", None, True):
            with self.subTest(bad=bad), self.assertRaisesRegex(TokenMeterError, "must be an int"):
                UsageRecord("alpha", bad, 0)

    def test_rejects_bad_model(self):
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(TokenMeterError):
                UsageRecord(bad, 0, 0)

    def test_error_is_value_error(self):
        with self.assertRaises(ValueError):
            UsageRecord("alpha", -1, 0)


class ModelPriceTests(unittest.TestCase):
    def test_rejects_negative_rate(self):
        with self.assertRaisesRegex(TokenMeterError, "output_rate"):
            ModelPrice(input_rate=1, output_rate=-1)

    def test_rejects_non_int_rate(self):
        with self.assertRaisesRegex(TokenMeterError, "cached_input_rate"):
            ModelPrice(input_rate=1, output_rate=1, cached_input_rate=0.5)


class ParseRecordTests(unittest.TestCase):
    def test_parses_full_mapping(self):
        raw = {"model": "alpha", "input_tokens": 10, "output_tokens": 2, "cached_input_tokens": 4}
        self.assertEqual(parse_record(raw), UsageRecord("alpha", 10, 2, 4))

    def test_cached_key_is_optional(self):
        raw = {"model": "alpha", "input_tokens": 10, "output_tokens": 2}
        self.assertEqual(parse_record(raw), UsageRecord("alpha", 10, 2, 0))

    def test_rejects_non_mapping(self):
        for bad in (None, [], ("alpha", 1, 1), UsageRecord):
            with self.subTest(bad=bad), self.assertRaisesRegex(TokenMeterError, "mapping"):
                parse_record(bad)

    def test_rejects_missing_keys(self):
        with self.assertRaisesRegex(TokenMeterError, "missing keys: input_tokens, output_tokens"):
            parse_record({"model": "alpha"})

    def test_rejects_unexpected_keys(self):
        raw = {"model": "alpha", "input_tokens": 1, "output_tokens": 1, "price": 9}
        with self.assertRaisesRegex(TokenMeterError, "unexpected keys: price"):
            parse_record(raw)

    def test_rejects_malformed_values(self):
        raw = {"model": "alpha", "input_tokens": "10", "output_tokens": 1}
        with self.assertRaisesRegex(TokenMeterError, "input_tokens must be an int"):
            parse_record(raw)


class AggregateUsageTests(unittest.TestCase):
    def test_empty_input(self):
        report = aggregate_usage([], PRICES)
        self.assertEqual(report, UsageReport(models=()))
        self.assertEqual(report.total_cost_microdollars, 0)
        self.assertEqual(report.record_count, 0)
        self.assertIsNone(report.cache_hit_ratio)
        self.assertEqual(report.unknown_models, ())

    def test_empty_price_table_marks_everything_unknown(self):
        report = aggregate_usage([UsageRecord("alpha", 10, 1)], {})
        self.assertEqual(report.unknown_models, ("alpha",))
        self.assertEqual(report.total_cost_microdollars, 0)

    def test_exact_cost_with_cache_split(self):
        # 1M uncached input at $3, 1M cached at $0.30, 1M output at $15.
        record = UsageRecord("alpha", 2_000_000, 1_000_000, 1_000_000)
        report = aggregate_usage([record], PRICES)
        self.assertEqual(report.models[0].cost_microdollars, 18_300_000)
        self.assertEqual(report.total_cost_microdollars, 18_300_000)

    def test_cost_is_summed_exactly_before_rounding(self):
        # Each record costs 0.3 microdollars; rounding per record would give 0.
        records = [UsageRecord("alpha", 1, 0, 1)] * 10
        self.assertEqual(aggregate_usage(records, PRICES).total_cost_microdollars, 3)

    def test_rounds_half_up(self):
        # beta: 1 microdollar per million tokens.
        cases = {499_999: 0, 500_000: 1, 1_499_999: 1, 1_500_000: 2}
        for tokens, expected in cases.items():
            with self.subTest(tokens=tokens):
                report = aggregate_usage([UsageRecord("beta", tokens, 0)], PRICES)
                self.assertEqual(report.total_cost_microdollars, expected)

    def test_large_values_stay_exact(self):
        tokens = 10**15
        report = aggregate_usage([UsageRecord("alpha", tokens, tokens)], PRICES)
        self.assertEqual(report.total_cost_microdollars, 18 * tokens)
        self.assertIsInstance(report.total_cost_microdollars, int)

    def test_zero_token_records_cost_nothing(self):
        report = aggregate_usage([UsageRecord("alpha", 0, 0)], PRICES)
        usage = report.models[0]
        self.assertEqual(usage.cost_microdollars, 0)
        self.assertIsNone(usage.cache_hit_ratio)

    def test_aggregates_per_model_and_sorts_by_name(self):
        records = [
            UsageRecord("beta", 1_000_000, 0),
            {"model": "alpha", "input_tokens": 100, "output_tokens": 10, "cached_input_tokens": 25},
            UsageRecord("alpha", 300, 20, 75),
        ]
        report = aggregate_usage(records, PRICES)
        self.assertEqual([usage.model for usage in report.models], ["alpha", "beta"])
        alpha = report.models[0]
        self.assertEqual(
            alpha,
            ModelUsage(
                model="alpha",
                record_count=2,
                input_tokens=400,
                cached_input_tokens=100,
                output_tokens=30,
                cost_microdollars=1380,
            ),
        )
        self.assertEqual(alpha.cache_hit_ratio, 0.25)
        self.assertEqual(report.record_count, 3)
        self.assertEqual(report.input_tokens, 1_000_400)
        self.assertEqual(report.output_tokens, 30)
        self.assertEqual(report.total_cost_microdollars, 1381)

    def test_output_order_is_independent_of_input_order(self):
        records = [
            UsageRecord("gamma", 5, 5),
            UsageRecord("alpha", 4, 1, 2),
            UsageRecord("beta", 3, 3),
            UsageRecord("alpha", 1, 1),
        ]
        forward = aggregate_usage(records, PRICES)
        backward = aggregate_usage(list(reversed(records)), PRICES)
        self.assertEqual(forward, backward)
        self.assertEqual([usage.model for usage in forward.models], ["alpha", "beta", "gamma"])

    def test_unknown_models_are_isolated(self):
        records = [
            UsageRecord("zeta", 1_000_000, 1_000_000),
            UsageRecord("alpha", 1_000_000, 0),
            UsageRecord("omega", 10, 0, 10),
        ]
        report = aggregate_usage(records, PRICES)
        self.assertEqual(report.unknown_models, ("omega", "zeta"))
        self.assertEqual([usage.model for usage in report.priced], ["alpha"])
        self.assertTrue(all(usage.cost_microdollars is None for usage in report.unknown))
        self.assertEqual(report.total_cost_microdollars, 3_000_000)
        # Unknown-cost models still count toward token totals and cache ratio.
        self.assertEqual(report.input_tokens, 2_000_010)
        self.assertEqual(report.cached_input_tokens, 10)
        self.assertEqual(report.unknown[0].cache_hit_ratio, 1.0)

    def test_overall_cache_hit_ratio(self):
        records = [UsageRecord("alpha", 30, 0, 10), UsageRecord("beta", 10, 0, 0)]
        self.assertEqual(aggregate_usage(records, PRICES).cache_hit_ratio, 0.25)

    def test_accepts_any_iterable(self):
        records = (UsageRecord("beta", 1_000_000, 0) for _ in range(2))
        self.assertEqual(aggregate_usage(records, PRICES).total_cost_microdollars, 2)

    def test_malformed_record_reports_index(self):
        records = [UsageRecord("alpha", 1, 1), {"model": "alpha", "input_tokens": -5, "output_tokens": 0}]
        with self.assertRaisesRegex(TokenMeterError, r"^record 1: input_tokens must be non-negative"):
            aggregate_usage(records, PRICES)

    def test_non_mapping_record_rejected(self):
        with self.assertRaisesRegex(TokenMeterError, r"^record 0: record must be a mapping"):
            aggregate_usage(["alpha"], PRICES)

    def test_rejects_malformed_price_table(self):
        cases = (
            None,
            {"alpha": 3},
            {"": ModelPrice(1, 1)},
            {3: ModelPrice(1, 1)},
        )
        for prices in cases:
            with self.subTest(prices=prices), self.assertRaises(TokenMeterError):
                aggregate_usage([], prices)

    def test_report_is_immutable(self):
        report = aggregate_usage([UsageRecord("alpha", 1, 1)], PRICES)
        with self.assertRaises(AttributeError):
            report.models = ()
        with self.assertRaises(AttributeError):
            report.models[0].input_tokens = 5


if __name__ == "__main__":
    unittest.main()
