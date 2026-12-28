import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_token_meter_131 import (
    MeterReport,
    ModelTotals,
    TokenUsage,
    aggregate_usage,
    parse_usage,
)


def record(model: str = "m", **fields: object) -> dict[str, object]:
    return {"model": model, "input_tokens": 10, "output_tokens": 5, **fields}


class TestParseUsage(unittest.TestCase):
    def test_full_record(self) -> None:
        usage = parse_usage(record("gpt", cached_input_tokens=4, cost_microdollars=1234))
        self.assertEqual(
            usage,
            TokenUsage(
                model="gpt",
                input_tokens=10,
                output_tokens=5,
                cached_input_tokens=4,
                cost_microdollars=1234,
            ),
        )

    def test_optional_fields_default(self) -> None:
        usage = parse_usage(record())
        self.assertEqual(usage.cached_input_tokens, 0)
        self.assertIsNone(usage.cost_microdollars)

    def test_explicit_none_cost_is_unknown(self) -> None:
        self.assertIsNone(parse_usage(record(cost_microdollars=None)).cost_microdollars)

    def test_model_is_stripped(self) -> None:
        self.assertEqual(parse_usage(record("  claude  ")).model, "claude")

    def test_boundary_values(self) -> None:
        zero = parse_usage(
            {"model": "m", "input_tokens": 0, "output_tokens": 0, "cost_microdollars": 0}
        )
        self.assertEqual((zero.input_tokens, zero.output_tokens, zero.cost_microdollars), (0, 0, 0))
        full_cache = parse_usage(record(cached_input_tokens=10))
        self.assertEqual(full_cache.cached_input_tokens, 10)
        huge = 10**30
        self.assertEqual(parse_usage(record(cost_microdollars=huge)).cost_microdollars, huge)

    def test_invalid_model_raises(self) -> None:
        for model in (None, "", "   ", 3):
            with self.subTest(model=model), self.assertRaises(ValueError):
                parse_usage({"model": model, "input_tokens": 1, "output_tokens": 1})

    def test_missing_token_field_raises(self) -> None:
        for missing in ("input_tokens", "output_tokens"):
            item = record()
            del item[missing]
            with self.subTest(missing=missing), self.assertRaisesRegex(ValueError, missing):
                parse_usage(item)

    def test_bad_numbers_raise(self) -> None:
        for field in ("input_tokens", "output_tokens", "cached_input_tokens", "cost_microdollars"):
            for bad in (-1, 1.5, "10", True, None):
                if field == "cost_microdollars" and bad is None:
                    continue
                with self.subTest(field=field, bad=bad), self.assertRaisesRegex(ValueError, field):
                    parse_usage(record(**{field: bad}))

    def test_cached_exceeding_input_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "exceeds"):
            parse_usage(record(cached_input_tokens=11))

    def test_unknown_fields_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown fields: cost, tokens"):
            parse_usage(record(tokens=1, cost=2))

    def test_non_mapping_raises(self) -> None:
        for bad in (None, [("model", "m")], "m"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_usage(bad)  # type: ignore[arg-type]

    def test_usage_is_frozen(self) -> None:
        usage = parse_usage(record())
        with self.assertRaises(FrozenInstanceError):
            usage.input_tokens = 0  # type: ignore[misc]


class TestAggregateUsage(unittest.TestCase):
    def test_empty_input(self) -> None:
        report = aggregate_usage([])
        self.assertEqual(report, MeterReport(models=(), total=ModelTotals(model="*")))
        self.assertEqual(report.unknown_cost_models, ())
        self.assertEqual(report.total.total_tokens, 0)
        self.assertIsNone(report.total.cache_hit_ratio)

    def test_sums_per_model_and_total(self) -> None:
        records = [
            {"model": "b", "input_tokens": 100, "output_tokens": 20,
             "cached_input_tokens": 25, "cost_microdollars": 1500},
            {"model": "a", "input_tokens": 40, "output_tokens": 10,
             "cached_input_tokens": 40, "cost_microdollars": 300},
            {"model": "b", "input_tokens": 300, "output_tokens": 30,
             "cached_input_tokens": 75, "cost_microdollars": 2501},
        ]
        report = aggregate_usage(records)
        self.assertEqual(
            report.models,
            (
                ModelTotals("a", 1, 40, 10, 40, 300, 0),
                ModelTotals("b", 2, 400, 50, 100, 4001, 0),
            ),
        )
        self.assertEqual(report.total, ModelTotals("*", 3, 440, 60, 140, 4301, 0))
        self.assertEqual(report.total.total_tokens, 500)
        self.assertEqual(report.models[0].cache_hit_ratio, 1.0)
        self.assertEqual(report.models[1].cache_hit_ratio, 0.25)

    def test_cost_totals_are_exact_integers(self) -> None:
        records = [record(cost_microdollars=1) for _ in range(1000)]
        records.append(record(cost_microdollars=10**18))
        total = aggregate_usage(records).total
        self.assertEqual(total.cost_microdollars, 10**18 + 1000)
        self.assertIsInstance(total.cost_microdollars, int)

    def test_unknown_cost_is_isolated(self) -> None:
        records = [
            record("known", cost_microdollars=700),
            record("mixed", cost_microdollars=200),
            record("mixed"),
            record("unpriced", cost_microdollars=None),
        ]
        report = aggregate_usage(records)
        by_model = {m.model: m for m in report.models}
        self.assertEqual(by_model["known"].unknown_cost_records, 0)
        self.assertEqual(
            (by_model["mixed"].cost_microdollars, by_model["mixed"].unknown_cost_records), (200, 1)
        )
        self.assertEqual(
            (by_model["unpriced"].cost_microdollars, by_model["unpriced"].unknown_cost_records),
            (0, 1),
        )
        self.assertEqual(report.total.cost_microdollars, 900)
        self.assertEqual(report.total.unknown_cost_records, 2)
        self.assertEqual(report.total.input_tokens, 40)
        self.assertEqual(report.unknown_cost_models, ("mixed", "unpriced"))

    def test_zero_input_cache_ratio_is_none(self) -> None:
        report = aggregate_usage([{"model": "m", "input_tokens": 0, "output_tokens": 9}])
        self.assertIsNone(report.models[0].cache_hit_ratio)
        self.assertEqual(report.models[0].total_tokens, 9)

    def test_order_independent_of_input_order(self) -> None:
        records = [
            record("zeta", cost_microdollars=3),
            record("alpha", cached_input_tokens=2),
            record("mid", cost_microdollars=5),
            record("alpha", cost_microdollars=7),
        ]
        forward = aggregate_usage(records)
        backward = aggregate_usage(list(reversed(records)))
        self.assertEqual(forward, backward)
        self.assertEqual([m.model for m in forward.models], ["alpha", "mid", "zeta"])

    def test_stripped_model_names_merge(self) -> None:
        report = aggregate_usage([record("m"), record(" m ")])
        self.assertEqual([(m.model, m.records) for m in report.models], [("m", 2)])

    def test_accepts_generator(self) -> None:
        report = aggregate_usage(record(name) for name in ("b", "a"))
        self.assertEqual([m.model for m in report.models], ["a", "b"])

    def test_malformed_record_raises(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_usage([record(), record(input_tokens=-5)])

    def test_report_is_frozen(self) -> None:
        report = aggregate_usage([record()])
        with self.assertRaises(FrozenInstanceError):
            report.total = ModelTotals("x")  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            report.models[0].records = 0  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
