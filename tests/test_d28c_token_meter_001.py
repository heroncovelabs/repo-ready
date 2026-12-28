import unittest

from repo_ready.d28c_token_meter_001 import (
    ModelUsage,
    TokenMeterError,
    UsageRecord,
    aggregate_usage,
    cache_hit_ratio,
    parse_usage_record,
)


def _raw(model="m-large", inp=100, out=10, cache=0, cost=500, **extra):
    record = {
        "model": model,
        "input_tokens": inp,
        "output_tokens": out,
        "cache_read_tokens": cache,
        "cost_microdollars": cost,
    }
    record.update(extra)
    return record


class TestCacheHitRatio(unittest.TestCase):
    def test_ratio(self) -> None:
        self.assertEqual(cache_hit_ratio(300, 100), 0.25)

    def test_boundaries(self) -> None:
        self.assertEqual(cache_hit_ratio(0, 0), 0.0)
        self.assertEqual(cache_hit_ratio(0, 50), 1.0)
        self.assertEqual(cache_hit_ratio(50, 0), 0.0)

    def test_rejects_invalid_counts(self) -> None:
        for args in [(-1, 0), (0, -1), (1.5, 0), (True, 0)]:
            with self.subTest(args=args):
                with self.assertRaises(TokenMeterError):
                    cache_hit_ratio(*args)


class TestParseUsageRecord(unittest.TestCase):
    def test_valid_record(self) -> None:
        self.assertEqual(
            parse_usage_record(_raw(cache=5)),
            UsageRecord("m-large", 100, 10, 5, 500),
        )

    def test_cost_is_optional_and_may_be_none(self) -> None:
        raw = _raw()
        del raw["cost_microdollars"]
        self.assertIsNone(parse_usage_record(raw).cost_microdollars)
        self.assertIsNone(parse_usage_record(_raw(cost=None)).cost_microdollars)

    def test_zero_values_accepted(self) -> None:
        record = parse_usage_record(_raw(inp=0, out=0, cache=0, cost=0))
        self.assertEqual(record.cost_microdollars, 0)

    def test_large_integers_stay_exact(self) -> None:
        big = 10**30 + 1
        self.assertEqual(parse_usage_record(_raw(cost=big)).cost_microdollars, big)

    def test_rejects_non_mapping(self) -> None:
        for raw in [None, [], "record", 3]:
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(TokenMeterError, "mapping"):
                    parse_usage_record(raw)

    def test_rejects_missing_fields(self) -> None:
        raw = _raw()
        del raw["output_tokens"]
        del raw["model"]
        with self.assertRaisesRegex(
            TokenMeterError, "missing fields: model, output_tokens"
        ):
            parse_usage_record(raw)

    def test_rejects_unknown_fields(self) -> None:
        with self.assertRaisesRegex(TokenMeterError, "unknown fields: extra"):
            parse_usage_record(_raw(extra=1))

    def test_rejects_bad_model(self) -> None:
        for model in ["", "   ", None, 7]:
            with self.subTest(model=model):
                with self.assertRaisesRegex(TokenMeterError, "model"):
                    parse_usage_record(_raw(model=model))

    def test_rejects_bad_token_counts(self) -> None:
        for field in ["input_tokens", "output_tokens", "cache_read_tokens"]:
            for value in [-1, 1.0, "10", None, False]:
                with self.subTest(field=field, value=value):
                    raw = _raw()
                    raw[field] = value
                    with self.assertRaisesRegex(TokenMeterError, field):
                        parse_usage_record(raw)

    def test_rejects_bad_cost(self) -> None:
        for value in [-1, 0.5, "100", True]:
            with self.subTest(value=value):
                with self.assertRaisesRegex(TokenMeterError, "cost_microdollars"):
                    parse_usage_record(_raw(cost=value))

    def test_dataclass_validates_directly(self) -> None:
        with self.assertRaises(TokenMeterError):
            UsageRecord("m", -1, 0, 0)


class TestAggregateUsage(unittest.TestCase):
    def test_empty_input(self) -> None:
        report = aggregate_usage([])
        self.assertEqual(report.models, ())
        self.assertEqual(report.record_count, 0)
        self.assertEqual(report.input_tokens, 0)
        self.assertEqual(report.output_tokens, 0)
        self.assertEqual(report.cache_read_tokens, 0)
        self.assertEqual(report.cost_microdollars, 0)
        self.assertEqual(report.unknown_cost_records, 0)
        self.assertEqual(report.unknown_cost_models, ())
        self.assertEqual(report.cache_hit_ratio, 0.0)

    def test_happy_path_per_model_and_totals(self) -> None:
        report = aggregate_usage(
            [
                _raw("m-small", inp=60, out=5, cache=40, cost=7),
                _raw("m-large", inp=300, out=30, cache=100, cost=1_000_001),
                _raw("m-small", inp=40, out=5, cache=60, cost=3),
            ]
        )
        self.assertEqual(
            report.models,
            (
                ModelUsage("m-large", 1, 300, 30, 100, 1_000_001, 0, 0.25),
                ModelUsage("m-small", 2, 100, 10, 100, 10, 0, 0.5),
            ),
        )
        self.assertEqual(report.record_count, 3)
        self.assertEqual(report.input_tokens, 400)
        self.assertEqual(report.output_tokens, 40)
        self.assertEqual(report.cache_read_tokens, 200)
        self.assertEqual(report.cost_microdollars, 1_000_011)
        self.assertAlmostEqual(report.cache_hit_ratio, 200 / 600)

    def test_unknown_costs_are_isolated(self) -> None:
        report = aggregate_usage(
            [
                _raw("m-b", inp=10, cost=None),
                _raw("m-a", inp=20, cost=250),
                _raw("m-b", inp=30, cost=100),
                _raw("m-c", inp=5, cost=None),
            ]
        )
        self.assertEqual(report.cost_microdollars, 350)
        self.assertEqual(report.unknown_cost_records, 2)
        self.assertEqual(report.unknown_cost_models, ("m-b", "m-c"))
        self.assertEqual(report.input_tokens, 65)
        by_model = {m.model: m for m in report.models}
        self.assertEqual(by_model["m-b"].cost_microdollars, 100)
        self.assertEqual(by_model["m-b"].unknown_cost_records, 1)
        self.assertEqual(by_model["m-c"].cost_microdollars, 0)
        self.assertEqual(by_model["m-c"].unknown_cost_records, 1)

    def test_output_independent_of_input_order(self) -> None:
        records = [
            _raw("zeta", inp=1, cost=1),
            _raw("alpha", inp=2, cost=None),
            _raw("mid", inp=3, cost=3),
            _raw("alpha", inp=4, cost=4),
        ]
        forward = aggregate_usage(records)
        backward = aggregate_usage(list(reversed(records)))
        self.assertEqual(forward, backward)
        self.assertEqual([m.model for m in forward.models], ["alpha", "mid", "zeta"])

    def test_accepts_usage_records_and_generators(self) -> None:
        report = aggregate_usage(
            r for r in [UsageRecord("m", 1, 2, 3, 4), _raw("m", 1, 2, 3, 4)]
        )
        self.assertEqual(report.models, (ModelUsage("m", 2, 2, 4, 6, 8, 0, 0.75),))

    def test_malformed_record_reports_index(self) -> None:
        with self.assertRaisesRegex(TokenMeterError, r"^record 1: .*input_tokens"):
            aggregate_usage([_raw(), _raw(inp=-5)])

    def test_rejects_non_iterable_of_records(self) -> None:
        for records in ["abc", b"abc", _raw()]:
            with self.subTest(records=records):
                with self.assertRaisesRegex(TokenMeterError, "iterable"):
                    aggregate_usage(records)

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_usage([None])


if __name__ == "__main__":
    unittest.main()
