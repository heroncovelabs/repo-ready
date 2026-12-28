import unittest

from repo_ready.d28c_token_meter_161 import (
    ModelPrice,
    ModelSummary,
    TokenMeterError,
    UsageRecord,
    aggregate_usage,
    cache_hit_ratio,
    parse_record,
)

PRICES = {
    "alpha": ModelPrice(input_per_mtok=3_000_000, cached_input_per_mtok=300_000, output_per_mtok=15_000_000),
    "beta": ModelPrice(input_per_mtok=150_000, cached_input_per_mtok=75_000, output_per_mtok=600_000),
}


def raw(model="alpha", input_tokens=0, cached_tokens=0, output_tokens=0):
    return {
        "model": model,
        "input_tokens": input_tokens,
        "cached_tokens": cached_tokens,
        "output_tokens": output_tokens,
    }


class TestValidation(unittest.TestCase):
    def test_parse_record_happy_path(self) -> None:
        record = parse_record(raw(input_tokens=10, cached_tokens=4, output_tokens=2))
        self.assertEqual(record, UsageRecord("alpha", 10, 4, 2))

    def test_parse_record_rejects_non_mapping(self) -> None:
        with self.assertRaisesRegex(TokenMeterError, "must be a mapping"):
            parse_record(["alpha", 1, 0, 1])  # type: ignore[arg-type]

    def test_parse_record_rejects_missing_and_unexpected_fields(self) -> None:
        record = raw()
        del record["cached_tokens"]
        with self.assertRaisesRegex(TokenMeterError, "missing fields: cached_tokens"):
            parse_record(record)
        with self.assertRaisesRegex(TokenMeterError, "unexpected fields: extra"):
            parse_record({**raw(), "extra": 1})

    def test_rejects_bad_counts(self) -> None:
        for bad in (-1, 1.5, "3", None, True):
            with self.subTest(bad=bad):
                with self.assertRaises(TokenMeterError):
                    parse_record(raw(input_tokens=bad))

    def test_rejects_bad_model(self) -> None:
        for bad in ("", "   ", " alpha", 7, None):
            with self.subTest(bad=bad):
                with self.assertRaises(TokenMeterError):
                    UsageRecord(bad, 0, 0, 0)  # type: ignore[arg-type]

    def test_cached_cannot_exceed_input(self) -> None:
        with self.assertRaisesRegex(TokenMeterError, "exceeds input_tokens"):
            UsageRecord("alpha", 5, 6, 0)
        self.assertEqual(UsageRecord("alpha", 5, 5, 0).cached_tokens, 5)

    def test_model_price_validation(self) -> None:
        with self.assertRaises(TokenMeterError):
            ModelPrice(-1, 0, 0)
        with self.assertRaises(TokenMeterError):
            ModelPrice(1, False, 0)  # type: ignore[arg-type]
        self.assertEqual(ModelPrice(0, 0, 0).output_per_mtok, 0)

    def test_aggregate_rejects_bad_price_table(self) -> None:
        with self.assertRaisesRegex(TokenMeterError, "prices must be a mapping"):
            aggregate_usage([], [("alpha", PRICES["alpha"])])  # type: ignore[arg-type]
        with self.assertRaisesRegex(TokenMeterError, "must be a ModelPrice"):
            aggregate_usage([], {"alpha": (1, 2, 3)})  # type: ignore[dict-item]
        with self.assertRaises(TokenMeterError):
            aggregate_usage([], {"": PRICES["alpha"]})

    def test_aggregate_reports_index_of_malformed_record(self) -> None:
        records = [raw(input_tokens=1), raw(output_tokens=-3)]
        with self.assertRaisesRegex(TokenMeterError, r"^record 1: output_tokens must be non-negative"):
            aggregate_usage(records, PRICES)


class TestCacheHitRatio(unittest.TestCase):
    def test_values(self) -> None:
        self.assertEqual(cache_hit_ratio(0, 0), 0.0)
        self.assertEqual(cache_hit_ratio(0, 10), 0.0)
        self.assertEqual(cache_hit_ratio(5, 20), 0.25)
        self.assertEqual(cache_hit_ratio(20, 20), 1.0)

    def test_invalid(self) -> None:
        with self.assertRaises(TokenMeterError):
            cache_hit_ratio(3, 2)
        with self.assertRaises(TokenMeterError):
            cache_hit_ratio(-1, 2)


class TestAggregateUsage(unittest.TestCase):
    def test_empty_input(self) -> None:
        report = aggregate_usage([], PRICES)
        self.assertEqual(report.models, ())
        self.assertEqual(report.total_cost_microdollars, 0)
        self.assertEqual(report.unknown_cost_models, ())
        self.assertEqual(report.record_count, 0)
        self.assertEqual(report.input_tokens, 0)
        self.assertEqual(report.cache_hit_ratio, 0.0)

    def test_exact_costs_per_model(self) -> None:
        records = [
            raw("alpha", input_tokens=1_000, cached_tokens=400, output_tokens=200),
            UsageRecord("alpha", 2_000, 0, 100),
            raw("beta", input_tokens=10_000, cached_tokens=10_000, output_tokens=0),
        ]
        report = aggregate_usage(records, PRICES)
        # alpha: 2600*3 + 400*0.3 + 300*15 = 7800 + 120 + 4500 microdollars
        # beta: 10000 * 0.075 = 750 microdollars
        self.assertEqual(
            report.models,
            (
                ModelSummary("alpha", 2, 3_000, 400, 300, 12_420),
                ModelSummary("beta", 1, 10_000, 10_000, 0, 750),
            ),
        )
        self.assertEqual(report.total_cost_microdollars, 13_170)
        self.assertEqual(report.models[1].cache_hit_ratio, 1.0)
        self.assertEqual(report.cached_tokens, 10_400)
        self.assertEqual(report.cache_hit_ratio, 10_400 / 13_000)

    def test_sub_microdollar_costs_summed_before_rounding(self) -> None:
        # Each record costs 0.6 microdollars; rounding per record would give 3.
        records = [raw("beta", output_tokens=1)] * 5
        report = aggregate_usage(records, PRICES)
        self.assertEqual(report.models[0].cost_microdollars, 3)
        records = [raw("beta", output_tokens=1)] * 4  # 2.4 -> 2
        self.assertEqual(aggregate_usage(records, PRICES).total_cost_microdollars, 2)

    def test_round_half_up_boundary(self) -> None:
        prices = {"m": ModelPrice(500_000, 0, 0)}
        self.assertEqual(aggregate_usage([raw("m", input_tokens=1)], prices).total_cost_microdollars, 1)
        prices = {"m": ModelPrice(499_999, 0, 0)}
        self.assertEqual(aggregate_usage([raw("m", input_tokens=1)], prices).total_cost_microdollars, 0)

    def test_large_values_stay_exact(self) -> None:
        big = 10**15
        report = aggregate_usage([raw("alpha", output_tokens=big)], PRICES)
        self.assertEqual(report.total_cost_microdollars, big * 15)

    def test_unknown_cost_models_are_isolated(self) -> None:
        records = [
            raw("zeta", input_tokens=50, cached_tokens=10, output_tokens=5),
            raw("alpha", output_tokens=1_000),
            raw("gamma", input_tokens=7),
            raw("zeta", input_tokens=50),
        ]
        report = aggregate_usage(records, PRICES)
        self.assertEqual([s.model for s in report.models], ["alpha", "gamma", "zeta"])
        self.assertEqual(report.unknown_cost_models, ("gamma", "zeta"))
        self.assertEqual(report.models[2], ModelSummary("zeta", 2, 100, 10, 5, None))
        self.assertEqual(report.total_cost_microdollars, 15_000)
        self.assertEqual(report.input_tokens, 107)
        self.assertEqual(report.output_tokens, 1_005)

    def test_zero_priced_model_is_known_not_unknown(self) -> None:
        report = aggregate_usage([raw("free", input_tokens=9)], {"free": ModelPrice(0, 0, 0)})
        self.assertEqual(report.models[0].cost_microdollars, 0)
        self.assertEqual(report.unknown_cost_models, ())

    def test_order_independent_and_accepts_generators(self) -> None:
        records = [
            raw("beta", input_tokens=3, output_tokens=1),
            raw("alpha", input_tokens=5, cached_tokens=2),
            raw("omega", output_tokens=4),
        ]
        forward = aggregate_usage(records, PRICES)
        backward = aggregate_usage((r for r in reversed(records)), PRICES)
        self.assertEqual(forward, backward)


if __name__ == "__main__":
    unittest.main()
