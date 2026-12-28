import unittest

from repo_ready.d28c_token_meter_061 import (
    ModelPrice,
    ModelUsage,
    TokenMeterError,
    UsageRecord,
    UsageReport,
    aggregate_usage,
    parse_record,
    record_cost_microdollars,
)

PRICES = {
    "alpha": ModelPrice(input_per_mtok=3_000_000, output_per_mtok=15_000_000, cache_read_per_mtok=300_000),
    "beta": ModelPrice(input_per_mtok=250_000, output_per_mtok=1_250_000),
}


class TestModelPrice(unittest.TestCase):
    def test_defaults_cache_read_to_zero(self) -> None:
        self.assertEqual(ModelPrice(1, 2).cache_read_per_mtok, 0)

    def test_zero_prices_allowed(self) -> None:
        self.assertEqual(ModelPrice(0, 0, 0), ModelPrice(0, 0))

    def test_rejects_negative_float_and_bool(self) -> None:
        for bad in (-1, 1.5, True, "3", None):
            with self.subTest(bad=bad), self.assertRaises(TokenMeterError):
                ModelPrice(bad, 1)  # type: ignore[arg-type]


class TestUsageRecord(unittest.TestCase):
    def test_valid_record(self) -> None:
        record = UsageRecord("alpha", 10, 5, 2)
        self.assertEqual((record.input_tokens, record.output_tokens, record.cache_read_tokens), (10, 5, 2))

    def test_rejects_bad_model(self) -> None:
        for bad in ("", " alpha", "alpha\n", 7, None):
            with self.subTest(bad=bad), self.assertRaises(TokenMeterError):
                UsageRecord(bad, 1, 1)  # type: ignore[arg-type]

    def test_rejects_bad_counts(self) -> None:
        for field in ("input_tokens", "output_tokens", "cache_read_tokens"):
            for bad in (-1, 2.0, False, "1"):
                kwargs = {"model": "alpha", "input_tokens": 0, "output_tokens": 0, field: bad}
                with self.subTest(field=field, bad=bad), self.assertRaises(TokenMeterError):
                    UsageRecord(**kwargs)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            UsageRecord("alpha", -1, 0)


class TestParseRecord(unittest.TestCase):
    def test_parses_with_optional_cache_reads(self) -> None:
        self.assertEqual(
            parse_record({"model": "alpha", "input_tokens": 1, "output_tokens": 2}),
            UsageRecord("alpha", 1, 2, 0),
        )
        self.assertEqual(
            parse_record({"model": "alpha", "input_tokens": 1, "output_tokens": 2, "cache_read_tokens": 3}),
            UsageRecord("alpha", 1, 2, 3),
        )

    def test_rejects_non_mapping(self) -> None:
        for bad in (None, [], ("alpha", 1, 2)):
            with self.subTest(bad=bad), self.assertRaises(TokenMeterError):
                parse_record(bad)  # type: ignore[arg-type]

    def test_rejects_missing_keys(self) -> None:
        with self.assertRaisesRegex(TokenMeterError, "missing keys: input_tokens, output_tokens"):
            parse_record({"model": "alpha"})

    def test_rejects_unknown_keys(self) -> None:
        with self.assertRaisesRegex(TokenMeterError, "unknown keys: cost, extra"):
            parse_record({"model": "a", "input_tokens": 1, "output_tokens": 1, "extra": 1, "cost": 2})

    def test_rejects_malformed_values(self) -> None:
        with self.assertRaises(TokenMeterError):
            parse_record({"model": "alpha", "input_tokens": "10", "output_tokens": 1})


class TestRecordCost(unittest.TestCase):
    def test_exact_cost(self) -> None:
        record = UsageRecord("alpha", 1_000, 500, 2_000)
        # 1000*3 + 500*15 + 2000*0.3 = 3000 + 7500 + 600 microdollars
        self.assertEqual(record_cost_microdollars(record, PRICES["alpha"]), 11_100)

    def test_rounds_half_up(self) -> None:
        price = ModelPrice(input_per_mtok=500_000, output_per_mtok=0)
        self.assertEqual(record_cost_microdollars(UsageRecord("m", 1, 0), price), 1)
        self.assertEqual(record_cost_microdollars(UsageRecord("m", 3, 0), price), 2)
        price = ModelPrice(input_per_mtok=499_999, output_per_mtok=0)
        self.assertEqual(record_cost_microdollars(UsageRecord("m", 1, 0), price), 0)

    def test_zero_tokens_cost_nothing(self) -> None:
        self.assertEqual(record_cost_microdollars(UsageRecord("alpha", 0, 0), PRICES["alpha"]), 0)

    def test_large_values_stay_exact(self) -> None:
        big = 10**15
        record = UsageRecord("m", big, big, big)
        price = ModelPrice(10**9, 10**9, 10**9)
        self.assertEqual(record_cost_microdollars(record, price), 3 * big * 1_000)


class TestAggregateUsage(unittest.TestCase):
    def test_empty_input(self) -> None:
        report = aggregate_usage([], PRICES)
        self.assertEqual(report, UsageReport(models=(), total_cost_microdollars=0))
        self.assertEqual(report.unknown_models, ())
        self.assertEqual(report.cache_hit_ratio, 0.0)

    def test_empty_prices_marks_everything_unknown(self) -> None:
        report = aggregate_usage([UsageRecord("alpha", 1, 1)], {})
        self.assertEqual(report.unknown_models, ("alpha",))
        self.assertEqual(report.total_cost_microdollars, 0)

    def test_sums_per_model_sorted_by_name(self) -> None:
        records = [
            UsageRecord("beta", 1_000_000, 0),
            UsageRecord("alpha", 1_000, 500, 2_000),
            {"model": "alpha", "input_tokens": 1_000, "output_tokens": 500, "cache_read_tokens": 2_000},
        ]
        report = aggregate_usage(records, PRICES)
        self.assertEqual(
            report.models,
            (
                ModelUsage("alpha", 2, 2_000, 1_000, 4_000, 22_200),
                ModelUsage("beta", 1, 1_000_000, 0, 0, 250_000),
            ),
        )
        self.assertEqual(report.total_cost_microdollars, 272_200)

    def test_total_is_sum_of_rounded_record_costs(self) -> None:
        price = {"m": ModelPrice(input_per_mtok=500_000, output_per_mtok=0)}
        report = aggregate_usage([UsageRecord("m", 1, 0)] * 3, price)
        self.assertEqual(report.total_cost_microdollars, 3)

    def test_unknown_models_are_isolated(self) -> None:
        records = [
            UsageRecord("zeta", 100, 100, 100),
            UsageRecord("alpha", 1_000, 500, 2_000),
            UsageRecord("gamma", 5, 5),
        ]
        report = aggregate_usage(records, PRICES)
        self.assertEqual([usage.model for usage in report.models], ["alpha", "gamma", "zeta"])
        self.assertEqual(report.unknown_models, ("gamma", "zeta"))
        self.assertEqual(report.total_cost_microdollars, 11_100)
        zeta = report.models[2]
        self.assertIsNone(zeta.cost_microdollars)
        self.assertEqual((zeta.record_count, zeta.input_tokens, zeta.cache_read_tokens), (1, 100, 100))

    def test_zero_cost_priced_model_is_not_unknown(self) -> None:
        report = aggregate_usage([UsageRecord("free", 10, 10)], {"free": ModelPrice(0, 0)})
        self.assertEqual(report.models[0].cost_microdollars, 0)
        self.assertEqual(report.unknown_models, ())

    def test_cache_hit_ratios(self) -> None:
        records = [UsageRecord("alpha", 300, 0, 100), UsageRecord("beta", 100, 0, 500)]
        report = aggregate_usage(records, PRICES)
        self.assertEqual(report.models[0].cache_hit_ratio, 0.25)
        self.assertEqual(report.models[1].cache_hit_ratio, 500 / 600)
        self.assertEqual(report.cache_hit_ratio, 0.6)

    def test_cache_hit_ratio_without_prompt_tokens(self) -> None:
        report = aggregate_usage([UsageRecord("alpha", 0, 10)], PRICES)
        self.assertEqual(report.models[0].cache_hit_ratio, 0.0)
        self.assertEqual(report.cache_hit_ratio, 0.0)

    def test_order_independent(self) -> None:
        records = [UsageRecord("beta", 7, 3), UsageRecord("alpha", 1, 2, 3), UsageRecord("omega", 4, 4)]
        self.assertEqual(aggregate_usage(records, PRICES), aggregate_usage(list(reversed(records)), PRICES))

    def test_accepts_generator(self) -> None:
        report = aggregate_usage((UsageRecord("beta", n, 0) for n in range(4)), PRICES)
        self.assertEqual(report.models[0].input_tokens, 6)

    def test_rejects_malformed_record(self) -> None:
        with self.assertRaises(TokenMeterError):
            aggregate_usage([UsageRecord("alpha", 1, 1), {"model": "alpha", "input_tokens": -1, "output_tokens": 0}], PRICES)
        with self.assertRaises(TokenMeterError):
            aggregate_usage([42], PRICES)  # type: ignore[list-item]

    def test_rejects_malformed_prices(self) -> None:
        with self.assertRaises(TokenMeterError):
            aggregate_usage([], {"alpha": (1, 2)})  # type: ignore[dict-item]
        with self.assertRaises(TokenMeterError):
            aggregate_usage([], {"": ModelPrice(1, 1)})


if __name__ == "__main__":
    unittest.main()
