import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_token_meter_091 import (
    ModelPrice,
    ModelUsage,
    UsageRecord,
    aggregate_usage,
    parse_usage_record,
)

PRICES = {
    "alpha": ModelPrice(
        input_per_mtok=3_000_000, output_per_mtok=15_000_000, cached_input_per_mtok=300_000
    ),
    "beta": ModelPrice(
        input_per_mtok=150_000, output_per_mtok=600_000, cached_input_per_mtok=75_000
    ),
}


class TestAggregateUsage(unittest.TestCase):
    def test_aggregates_and_prices_per_model(self) -> None:
        records = [
            {"model": "beta", "input_tokens": 1_000_000, "output_tokens": 500_000},
            {
                "model": "alpha",
                "input_tokens": 2_000,
                "output_tokens": 1_000,
                "cached_input_tokens": 1_000,
            },
            UsageRecord("alpha", input_tokens=1_000, output_tokens=0),
        ]
        report = aggregate_usage(records, PRICES)

        self.assertEqual([m.model for m in report.models], ["alpha", "beta"])
        alpha, beta = report.models
        # 2000 uncached * 3 + 1000 cached * 0.3 + 1000 out * 15 microdollars.
        self.assertEqual(
            alpha,
            ModelUsage(
                model="alpha",
                records=2,
                input_tokens=3_000,
                cached_input_tokens=1_000,
                output_tokens=1_000,
                cost_microdollars=21_300,
            ),
        )
        self.assertEqual(beta.cost_microdollars, 150_000 + 300_000)
        self.assertEqual(report.input_tokens, 1_003_000)
        self.assertEqual(report.cached_input_tokens, 1_000)
        self.assertEqual(report.output_tokens, 501_000)
        self.assertEqual(report.cost_microdollars, 471_300)
        self.assertEqual(report.unknown_cost_models, ())

    def test_output_order_is_independent_of_input_order(self) -> None:
        records = [
            {"model": name, "input_tokens": 10, "output_tokens": 1}
            for name in ("gamma", "alpha", "beta", "alpha")
        ]
        forward = aggregate_usage(records, PRICES)
        backward = aggregate_usage(list(reversed(records)), PRICES)
        self.assertEqual(forward, backward)
        self.assertEqual([m.model for m in forward.models], ["alpha", "beta", "gamma"])

    def test_empty_input_yields_zero_report(self) -> None:
        report = aggregate_usage([], PRICES)
        self.assertEqual(report.models, ())
        self.assertEqual(report.input_tokens, 0)
        self.assertEqual(report.cached_input_tokens, 0)
        self.assertEqual(report.output_tokens, 0)
        self.assertEqual(report.cost_microdollars, 0)
        self.assertEqual(report.unknown_cost_models, ())
        self.assertIsNone(report.cache_hit_ratio)

    def test_empty_prices_isolates_everything_as_unknown(self) -> None:
        report = aggregate_usage(
            [{"model": "alpha", "input_tokens": 5, "output_tokens": 5}], {}
        )
        self.assertEqual(report.unknown_cost_models, ("alpha",))
        self.assertIsNone(report.models[0].cost_microdollars)
        self.assertEqual(report.cost_microdollars, 0)

    def test_accepts_generator_input(self) -> None:
        records = (
            {"model": "beta", "input_tokens": n, "output_tokens": 0} for n in (1, 2)
        )
        report = aggregate_usage(records, PRICES)
        self.assertEqual(report.models[0].records, 2)
        self.assertEqual(report.input_tokens, 3)


class TestUnknownCostIsolation(unittest.TestCase):
    def test_unpriced_models_are_counted_but_not_costed(self) -> None:
        records = [
            {"model": "zeta", "input_tokens": 400, "output_tokens": 40, "cached_input_tokens": 100},
            {"model": "beta", "input_tokens": 1_000_000, "output_tokens": 0},
            {"model": "omega", "input_tokens": 7, "output_tokens": 3},
        ]
        report = aggregate_usage(records, PRICES)

        self.assertEqual(report.unknown_cost_models, ("omega", "zeta"))
        costs = {m.model: m.cost_microdollars for m in report.models}
        self.assertEqual(costs, {"beta": 150_000, "omega": None, "zeta": None})
        self.assertEqual(report.cost_microdollars, 150_000)
        self.assertEqual(report.input_tokens, 1_000_407)
        self.assertEqual(report.output_tokens, 43)
        self.assertEqual(report.cached_input_tokens, 100)

    def test_zero_price_is_known_not_unknown(self) -> None:
        free = {"free": ModelPrice(0, 0, 0)}
        report = aggregate_usage(
            [{"model": "free", "input_tokens": 9, "output_tokens": 9}], free
        )
        self.assertEqual(report.models[0].cost_microdollars, 0)
        self.assertEqual(report.unknown_cost_models, ())


class TestExactMicrodollars(unittest.TestCase):
    def test_sub_microdollar_costs_accumulate_exactly(self) -> None:
        # Each record costs 0.15 microdollars; a float sum would drift.
        records = [{"model": "beta", "input_tokens": 1, "output_tokens": 0}] * 10
        report = aggregate_usage(records, PRICES)
        self.assertEqual(report.models[0].cost_microdollars, 2)  # 1.5 rounds up
        self.assertEqual(report.cost_microdollars, 2)

    def test_rounds_half_up_once(self) -> None:
        price = {"m": ModelPrice(input_per_mtok=500_000, output_per_mtok=0, cached_input_per_mtok=0)}
        one = aggregate_usage([{"model": "m", "input_tokens": 1, "output_tokens": 0}], price)
        self.assertEqual(one.cost_microdollars, 1)  # 0.5 rounds up
        below = {"m": ModelPrice(499_999, 0, 0)}
        two = aggregate_usage([{"model": "m", "input_tokens": 1, "output_tokens": 0}], below)
        self.assertEqual(two.cost_microdollars, 0)

    def test_grand_total_rounds_exact_sum_not_per_model_costs(self) -> None:
        prices = {"a": ModelPrice(400_000, 0, 0), "b": ModelPrice(400_000, 0, 0)}
        records = [
            {"model": "a", "input_tokens": 1, "output_tokens": 0},
            {"model": "b", "input_tokens": 1, "output_tokens": 0},
        ]
        report = aggregate_usage(records, prices)
        self.assertEqual([m.cost_microdollars for m in report.models], [0, 0])
        self.assertEqual(report.cost_microdollars, 1)  # 0.8 rounds up

    def test_large_counts_stay_exact(self) -> None:
        big = 10**15
        report = aggregate_usage(
            [{"model": "alpha", "input_tokens": big, "output_tokens": big}], PRICES
        )
        self.assertEqual(report.cost_microdollars, 18 * big)


class TestCacheHitRatio(unittest.TestCase):
    def test_ratios_per_model_and_overall(self) -> None:
        records = [
            {"model": "alpha", "input_tokens": 100, "output_tokens": 0, "cached_input_tokens": 25},
            {"model": "beta", "input_tokens": 300, "output_tokens": 0, "cached_input_tokens": 300},
        ]
        report = aggregate_usage(records, PRICES)
        self.assertEqual([m.cache_hit_ratio for m in report.models], [0.25, 1.0])
        self.assertEqual(report.cache_hit_ratio, 325 / 400)

    def test_ratio_is_none_without_input_tokens(self) -> None:
        report = aggregate_usage(
            [{"model": "alpha", "input_tokens": 0, "output_tokens": 50}], PRICES
        )
        self.assertIsNone(report.models[0].cache_hit_ratio)
        self.assertIsNone(report.cache_hit_ratio)

    def test_zero_cached_gives_zero_ratio(self) -> None:
        report = aggregate_usage(
            [{"model": "alpha", "input_tokens": 10, "output_tokens": 0}], PRICES
        )
        self.assertEqual(report.cache_hit_ratio, 0.0)


class TestValidation(unittest.TestCase):
    def assert_record_error(self, record: object, exc: type[Exception], text: str) -> None:
        with self.assertRaises(exc) as ctx:
            aggregate_usage([{"model": "alpha", "input_tokens": 1, "output_tokens": 1}, record], PRICES)
        self.assertIn("record 1:", str(ctx.exception))
        self.assertIn(text, str(ctx.exception))

    def test_rejects_non_mapping_record(self) -> None:
        self.assert_record_error(["alpha", 1, 1], TypeError, "must be a mapping")

    def test_rejects_missing_keys(self) -> None:
        self.assert_record_error({"model": "alpha"}, ValueError, "input_tokens, output_tokens")

    def test_rejects_unknown_keys(self) -> None:
        record = {"model": "alpha", "input_tokens": 1, "output_tokens": 1, "cost": 3}
        self.assert_record_error(record, ValueError, "unknown keys: cost")

    def test_rejects_bad_model(self) -> None:
        self.assert_record_error({"model": "  ", "input_tokens": 1, "output_tokens": 1}, ValueError, "non-empty")
        self.assert_record_error({"model": 7, "input_tokens": 1, "output_tokens": 1}, TypeError, "model must be a str")

    def test_rejects_non_int_counts(self) -> None:
        for bad in (1.0, "1", None, True):
            with self.subTest(bad=bad):
                record = {"model": "alpha", "input_tokens": bad, "output_tokens": 1}
                self.assert_record_error(record, TypeError, "input_tokens must be an int")

    def test_rejects_negative_counts(self) -> None:
        record = {"model": "alpha", "input_tokens": 1, "output_tokens": -1}
        self.assert_record_error(record, ValueError, "output_tokens must be non-negative")

    def test_rejects_cached_above_input(self) -> None:
        record = {"model": "alpha", "input_tokens": 1, "output_tokens": 0, "cached_input_tokens": 2}
        self.assert_record_error(record, ValueError, "exceeds input_tokens")

    def test_cached_equal_to_input_is_allowed(self) -> None:
        record = parse_usage_record(
            {"model": "alpha", "input_tokens": 4, "output_tokens": 0, "cached_input_tokens": 4}
        )
        self.assertEqual(record.cached_input_tokens, 4)

    def test_rejects_bad_prices(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage([], [("alpha", PRICES["alpha"])])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            aggregate_usage([], {"alpha": (1, 2, 3)})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            aggregate_usage([], {"": PRICES["alpha"]})

    def test_model_price_validates_fields(self) -> None:
        with self.assertRaises(ValueError):
            ModelPrice(-1, 0, 0)
        with self.assertRaises(TypeError):
            ModelPrice(0, 1.5, 0)  # type: ignore[arg-type]

    def test_usage_record_validates_directly(self) -> None:
        with self.assertRaises(ValueError):
            UsageRecord("alpha", input_tokens=1, output_tokens=0, cached_input_tokens=5)

    def test_dataclasses_are_frozen(self) -> None:
        record = UsageRecord("alpha", 1, 1)
        with self.assertRaises(FrozenInstanceError):
            record.model = "beta"  # type: ignore[misc]
        report = aggregate_usage([record], PRICES)
        with self.assertRaises(FrozenInstanceError):
            report.cost_microdollars = 0  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
