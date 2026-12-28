import dataclasses
import unittest

from repo_ready.d28c_token_meter_121 import (
    ModelUsage,
    TokenMeterError,
    UsageRecord,
    UsageSummary,
    cache_hit_ratio,
    parse_record,
    summarize_usage,
)


def rec(model: str, inp: int, out: int, cached: int = 0, cost: int | None = None) -> dict:
    raw = {"model": model, "input_tokens": inp, "output_tokens": out, "cached_input_tokens": cached}
    if cost is not None:
        raw["cost_microdollars"] = cost
    return raw


RECORDS = [
    rec("m-small", 1000, 200, 250, 1500),
    rec("m-large", 4000, 1000, 3000, 9000),
    rec("m-small", 1000, 100, 750, 700),
    rec("m-large", 2000, 500, 0),
]


class TestHappyPath(unittest.TestCase):
    def test_per_model_totals_sorted_by_name(self) -> None:
        summary = summarize_usage(RECORDS)
        self.assertEqual([m.model for m in summary.models], ["m-large", "m-small"])
        large, small = summary.models
        self.assertEqual(
            small,
            ModelUsage(
                model="m-small",
                record_count=2,
                input_tokens=2000,
                output_tokens=300,
                cached_input_tokens=1000,
                cache_hit_ratio=0.5,
                known_cost_microdollars=2200,
                unknown_cost_records=0,
            ),
        )
        self.assertEqual(large.record_count, 2)
        self.assertEqual(large.input_tokens, 6000)
        self.assertEqual(large.cache_hit_ratio, 0.5)
        self.assertEqual(large.known_cost_microdollars, 9000)
        self.assertEqual(large.unknown_cost_records, 1)

    def test_summary_totals(self) -> None:
        summary = summarize_usage(RECORDS)
        self.assertEqual(summary.record_count, 4)
        self.assertEqual(summary.input_tokens, 8000)
        self.assertEqual(summary.output_tokens, 1800)
        self.assertEqual(summary.cached_input_tokens, 4000)
        self.assertEqual(summary.cache_hit_ratio, 0.5)
        self.assertEqual(summary.total_cost_microdollars, 11200)
        self.assertIsInstance(summary.total_cost_microdollars, int)

    def test_unknown_cost_isolated_from_known_total(self) -> None:
        summary = summarize_usage(RECORDS)
        self.assertEqual(summary.unknown_cost_records, 1)
        self.assertEqual(summary.unknown_cost_models, ("m-large",))
        known_only = summarize_usage(RECORDS[:3])
        self.assertEqual(known_only.total_cost_microdollars, summary.total_cost_microdollars)
        self.assertEqual(known_only.unknown_cost_models, ())

    def test_accepts_usage_record_instances(self) -> None:
        records = [parse_record(r) for r in RECORDS]
        self.assertEqual(summarize_usage(records), summarize_usage(RECORDS))

    def test_accepts_generator(self) -> None:
        self.assertEqual(summarize_usage(r for r in RECORDS), summarize_usage(RECORDS))

    def test_parse_record_defaults(self) -> None:
        record = parse_record({"model": "m", "input_tokens": 5, "output_tokens": 1})
        self.assertEqual(record, UsageRecord("m", 5, 1, 0, None))

    def test_exact_large_integer_costs(self) -> None:
        big = 10**18 + 1
        summary = summarize_usage([rec("m", 1, 1, 0, big), rec("m", 1, 1, 0, big)])
        self.assertEqual(summary.total_cost_microdollars, 2 * big)

    def test_result_is_frozen(self) -> None:
        summary = summarize_usage(RECORDS)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            summary.record_count = 0  # type: ignore[misc]


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(
            summarize_usage([]),
            UsageSummary(
                models=(),
                record_count=0,
                input_tokens=0,
                output_tokens=0,
                cached_input_tokens=0,
                cache_hit_ratio=0.0,
                total_cost_microdollars=0,
                unknown_cost_records=0,
                unknown_cost_models=(),
            ),
        )

    def test_zero_tokens_has_zero_ratio(self) -> None:
        summary = summarize_usage([rec("m", 0, 0, 0, 0)])
        self.assertEqual(summary.cache_hit_ratio, 0.0)
        self.assertEqual(summary.total_cost_microdollars, 0)
        self.assertEqual(summary.unknown_cost_records, 0)

    def test_fully_cached_ratio_is_one(self) -> None:
        self.assertEqual(summarize_usage([rec("m", 7, 0, 7)]).cache_hit_ratio, 1.0)

    def test_cache_hit_ratio_helper(self) -> None:
        self.assertEqual(cache_hit_ratio(0, 0), 0.0)
        self.assertEqual(cache_hit_ratio(1, 4), 0.25)
        with self.assertRaises(TokenMeterError):
            cache_hit_ratio(5, 4)
        with self.assertRaises(TokenMeterError):
            cache_hit_ratio(-1, 4)

    def test_output_independent_of_input_order(self) -> None:
        self.assertEqual(summarize_usage(RECORDS), summarize_usage(list(reversed(RECORDS))))

    def test_all_unknown_costs(self) -> None:
        summary = summarize_usage([rec("b", 1, 1), rec("a", 1, 1)])
        self.assertEqual(summary.total_cost_microdollars, 0)
        self.assertEqual(summary.unknown_cost_records, 2)
        self.assertEqual(summary.unknown_cost_models, ("a", "b"))


class TestInvalidInput(unittest.TestCase):
    def assert_invalid(self, raw: object, fragment: str) -> None:
        with self.assertRaises(TokenMeterError) as ctx:
            summarize_usage([rec("ok", 1, 1), raw])  # type: ignore[list-item]
        self.assertIn("record 1", str(ctx.exception))
        self.assertIn(fragment, str(ctx.exception))

    def test_non_mapping_record(self) -> None:
        self.assert_invalid(["model"], "must be a mapping")

    def test_missing_field(self) -> None:
        self.assert_invalid({"model": "m", "input_tokens": 1}, "output_tokens")

    def test_unknown_field(self) -> None:
        raw = rec("m", 1, 1)
        raw["extra"] = "hunter2"
        with self.assertRaises(TokenMeterError) as ctx:
            parse_record(raw)
        self.assertIn("unknown field", str(ctx.exception))
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_bad_model(self) -> None:
        for model in ("", "   ", None, 3):
            with self.subTest(model=model):
                self.assert_invalid(rec(model, 1, 1), "model")  # type: ignore[arg-type]

    def test_negative_counts(self) -> None:
        self.assert_invalid(rec("m", -1, 1), "input_tokens must be non-negative")
        self.assert_invalid(rec("m", 1, -1), "output_tokens must be non-negative")
        self.assert_invalid(rec("m", 1, 1, -1), "cached_input_tokens must be non-negative")
        self.assert_invalid(rec("m", 1, 1, 0, -5), "cost_microdollars must be non-negative")

    def test_non_integer_counts(self) -> None:
        for value in (1.0, "1", True, None):
            with self.subTest(value=value):
                self.assert_invalid(rec("m", value, 1), "input_tokens must be an integer")  # type: ignore[arg-type]

    def test_float_cost_rejected(self) -> None:
        self.assert_invalid(rec("m", 1, 1, 0, 1.5), "cost_microdollars must be an integer")  # type: ignore[arg-type]

    def test_bool_cost_rejected(self) -> None:
        self.assert_invalid(rec("m", 1, 1, 0, True), "cost_microdollars must be an integer")  # type: ignore[arg-type]

    def test_cached_exceeds_input(self) -> None:
        self.assert_invalid(rec("m", 1, 1, 2), "must not exceed")

    def test_usage_record_validates_directly(self) -> None:
        with self.assertRaises(TokenMeterError):
            UsageRecord("m", 1, 1, cost_microdollars=-1)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(TokenMeterError, ValueError))


if __name__ == "__main__":
    unittest.main()
