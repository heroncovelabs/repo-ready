import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_token_meter_171 import (
    ModelUsage,
    TokenMeterReport,
    UsageRecord,
    aggregate_usage,
    parse_usage_record,
)

RECORDS = [
    {
        "model": "sonnet",
        "input_tokens": 1000,
        "output_tokens": 200,
        "cached_input_tokens": 250,
        "cost_microdollars": 4500,
    },
    {"model": "haiku", "input_tokens": 400, "output_tokens": 100, "cost_microdollars": 900},
    {
        "model": "sonnet",
        "input_tokens": 3000,
        "output_tokens": 600,
        "cached_input_tokens": 750,
        "cost_microdollars": 13500,
    },
    {"model": "local", "input_tokens": 50, "output_tokens": 10},
]


class TestAggregateUsage(unittest.TestCase):
    def test_per_model_totals_sorted_by_model(self) -> None:
        report = aggregate_usage(RECORDS)
        self.assertEqual([m.model for m in report.models], ["haiku", "local", "sonnet"])
        self.assertEqual(
            report.models[2],
            ModelUsage(
                model="sonnet",
                records=2,
                input_tokens=4000,
                output_tokens=800,
                cached_input_tokens=1000,
                cost_microdollars=18000,
                unknown_cost_records=0,
            ),
        )
        self.assertEqual(report.models[2].cache_hit_ratio, 0.25)
        self.assertTrue(report.models[2].cost_is_complete)

    def test_overall_totals(self) -> None:
        report = aggregate_usage(RECORDS)
        self.assertEqual(report.records, 4)
        self.assertEqual(report.input_tokens, 4450)
        self.assertEqual(report.output_tokens, 910)
        self.assertEqual(report.cached_input_tokens, 1000)
        self.assertEqual(report.cost_microdollars, 18900)
        self.assertEqual(report.cache_hit_ratio, 1000 / 4450)

    def test_unknown_cost_is_isolated(self) -> None:
        report = aggregate_usage(RECORDS)
        local = report.models[1]
        self.assertEqual(local.cost_microdollars, 0)
        self.assertEqual(local.unknown_cost_records, 1)
        self.assertFalse(local.cost_is_complete)
        self.assertEqual(report.unknown_cost_records, 1)
        self.assertEqual(report.unknown_cost_models, ("local",))
        self.assertFalse(report.cost_is_complete)

    def test_mixed_known_and_unknown_cost_for_one_model(self) -> None:
        report = aggregate_usage(
            [
                {"model": "m", "input_tokens": 10, "output_tokens": 1, "cost_microdollars": 7},
                {"model": "m", "input_tokens": 20, "output_tokens": 2, "cost_microdollars": None},
            ]
        )
        (usage,) = report.models
        self.assertEqual((usage.records, usage.input_tokens, usage.cost_microdollars), (2, 30, 7))
        self.assertEqual(usage.unknown_cost_records, 1)
        self.assertEqual(report.unknown_cost_models, ("m",))

    def test_zero_cost_is_known_not_unknown(self) -> None:
        report = aggregate_usage([{"model": "free", "input_tokens": 5, "output_tokens": 5, "cost_microdollars": 0}])
        self.assertEqual(report.cost_microdollars, 0)
        self.assertEqual(report.unknown_cost_models, ())
        self.assertTrue(report.cost_is_complete)

    def test_exact_integer_totals_for_large_values(self) -> None:
        big = 10**18 + 1
        records = [{"model": "m", "input_tokens": big, "output_tokens": 0, "cost_microdollars": big}] * 3
        report = aggregate_usage(records)
        self.assertEqual(report.cost_microdollars, 3 * big)
        self.assertEqual(report.input_tokens, 3 * big)
        self.assertIsInstance(report.cost_microdollars, int)

    def test_empty_input(self) -> None:
        self.assertEqual(
            aggregate_usage([]),
            TokenMeterReport(
                models=(),
                records=0,
                input_tokens=0,
                output_tokens=0,
                cached_input_tokens=0,
                cost_microdollars=0,
                unknown_cost_records=0,
                unknown_cost_models=(),
            ),
        )
        self.assertEqual(aggregate_usage([]).cache_hit_ratio, 0.0)
        self.assertTrue(aggregate_usage([]).cost_is_complete)

    def test_zero_tokens_and_full_cache_boundaries(self) -> None:
        report = aggregate_usage(
            [
                {"model": "empty", "input_tokens": 0, "output_tokens": 0},
                {"model": "full", "input_tokens": 8, "output_tokens": 0, "cached_input_tokens": 8},
            ]
        )
        empty, full = report.models
        self.assertEqual(empty.cache_hit_ratio, 0.0)
        self.assertEqual(full.cache_hit_ratio, 1.0)

    def test_order_independent_of_input_order(self) -> None:
        self.assertEqual(aggregate_usage(RECORDS), aggregate_usage(list(reversed(RECORDS))))

    def test_accepts_generators_and_usage_records(self) -> None:
        records = (UsageRecord(model=n, input_tokens=1, output_tokens=1, cost_microdollars=2) for n in ("b", "a"))
        report = aggregate_usage(records)
        self.assertEqual([m.model for m in report.models], ["a", "b"])
        self.assertEqual(report.cost_microdollars, 4)

    def test_model_names_are_stripped_and_merged(self) -> None:
        report = aggregate_usage(
            [
                {"model": " m ", "input_tokens": 1, "output_tokens": 0},
                {"model": "m", "input_tokens": 2, "output_tokens": 0},
            ]
        )
        self.assertEqual([(m.model, m.records) for m in report.models], [("m", 2)])

    def test_error_names_record_index(self) -> None:
        records = [RECORDS[0], {"model": "x", "input_tokens": -1, "output_tokens": 0}]
        with self.assertRaisesRegex(ValueError, r"^record 1: input_tokens must be non-negative"):
            aggregate_usage(records)

    def test_results_are_frozen(self) -> None:
        report = aggregate_usage(RECORDS)
        with self.assertRaises(FrozenInstanceError):
            report.cost_microdollars = 0  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            report.models[0].records = 0  # type: ignore[misc]


class TestParseUsageRecord(unittest.TestCase):
    def test_defaults(self) -> None:
        self.assertEqual(
            parse_usage_record({"model": "m", "input_tokens": 3, "output_tokens": 4}),
            UsageRecord(model="m", input_tokens=3, output_tokens=4, cached_input_tokens=0, cost_microdollars=None),
        )

    def test_rejects_non_mapping(self) -> None:
        for bad in (None, ["model", "m"], "model=m", 3):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "must be a mapping"):
                parse_usage_record(bad)  # type: ignore[arg-type]

    def test_rejects_missing_fields(self) -> None:
        for field in ("model", "input_tokens", "output_tokens"):
            item = {"model": "m", "input_tokens": 1, "output_tokens": 1}
            del item[field]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, f"missing {field}"):
                parse_usage_record(item)

    def test_rejects_unknown_fields(self) -> None:
        item = {"model": "m", "input_tokens": 1, "output_tokens": 1, "input_token": 1, "cost": 2}
        with self.assertRaisesRegex(ValueError, "unknown fields: cost, input_token"):
            parse_usage_record(item)

    def test_rejects_invalid_model(self) -> None:
        for model in ("", "   ", None, 7):
            with self.subTest(model=model), self.assertRaisesRegex(ValueError, "model"):
                parse_usage_record({"model": model, "input_tokens": 1, "output_tokens": 1})

    def test_rejects_invalid_counts(self) -> None:
        for field in ("input_tokens", "output_tokens", "cached_input_tokens", "cost_microdollars"):
            for value in (-1, 1.0, "1", True, None):
                if field == "cost_microdollars" and value is None:
                    continue
                item = {"model": "m", "input_tokens": 5, "output_tokens": 5, field: value}
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                    parse_usage_record(item)

    def test_rejects_cached_above_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "exceeds input_tokens"):
            parse_usage_record({"model": "m", "input_tokens": 5, "output_tokens": 0, "cached_input_tokens": 6})

    def test_usage_record_validates_on_construction(self) -> None:
        with self.assertRaises(ValueError):
            UsageRecord(model="m", input_tokens=1, output_tokens=-1)


if __name__ == "__main__":
    unittest.main()
