import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_token_meter_191 import (
    ModelTotals,
    TokenUsage,
    UsageReport,
    aggregate_usage,
    parse_usage_record,
)


def rec(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "model": "m1",
        "input_tokens": 100,
        "output_tokens": 10,
    }
    base.update(overrides)
    return base


class TestParseUsageRecord(unittest.TestCase):
    def test_full_record(self) -> None:
        usage = parse_usage_record(
            rec(cached_tokens=40, cost_microdollars=1234)
        )
        self.assertEqual(
            usage,
            TokenUsage("m1", 100, 10, 40, 1234),
        )
        self.assertTrue(usage.cost_known)

    def test_defaults_for_optional_fields(self) -> None:
        usage = parse_usage_record(rec())
        self.assertEqual(usage.cached_tokens, 0)
        self.assertIsNone(usage.cost_microdollars)
        self.assertFalse(usage.cost_known)

    def test_explicit_none_cost_is_unknown(self) -> None:
        self.assertIsNone(parse_usage_record(rec(cost_microdollars=None)).cost_microdollars)

    def test_zero_values_are_allowed(self) -> None:
        usage = parse_usage_record(
            rec(input_tokens=0, output_tokens=0, cached_tokens=0, cost_microdollars=0)
        )
        self.assertEqual(usage.cost_microdollars, 0)

    def test_cached_equal_to_input_is_allowed(self) -> None:
        self.assertEqual(parse_usage_record(rec(cached_tokens=100)).cached_tokens, 100)

    def test_huge_integers_are_exact(self) -> None:
        big = 10**30
        usage = parse_usage_record(rec(input_tokens=big, cost_microdollars=big))
        self.assertEqual(usage.cost_microdollars, big)

    def test_rejects_non_mapping(self) -> None:
        for bad in (None, [], "model", ("m1", 1, 2)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_usage_record(bad)

    def test_rejects_non_string_key(self) -> None:
        bad = rec()
        bad[1] = "x"  # type: ignore[index]
        with self.assertRaises(TypeError):
            parse_usage_record(bad)

    def test_rejects_unknown_keys(self) -> None:
        with self.assertRaises(ValueError):
            parse_usage_record(rec(currency="USD"))

    def test_rejects_missing_required_keys(self) -> None:
        for key in ("model", "input_tokens", "output_tokens"):
            bad = rec()
            del bad[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                parse_usage_record(bad)

    def test_rejects_wrong_model_type(self) -> None:
        for bad in (None, 1, ["m1"], b"m1"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_usage_record(rec(model=bad))

    def test_rejects_blank_model(self) -> None:
        for bad in ("", "   "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_usage_record(rec(model=bad))

    def test_rejects_bool_as_int(self) -> None:
        for key in ("input_tokens", "output_tokens", "cached_tokens", "cost_microdollars"):
            with self.subTest(key=key), self.assertRaises(TypeError):
                parse_usage_record(rec(**{key: True}))

    def test_rejects_float_as_int(self) -> None:
        for key in ("input_tokens", "output_tokens", "cached_tokens", "cost_microdollars"):
            with self.subTest(key=key), self.assertRaises(TypeError):
                parse_usage_record(rec(**{key: 1.0}))

    def test_rejects_string_numbers(self) -> None:
        with self.assertRaises(TypeError):
            parse_usage_record(rec(input_tokens="100"))

    def test_rejects_none_for_required_int(self) -> None:
        with self.assertRaises(TypeError):
            parse_usage_record(rec(output_tokens=None))

    def test_rejects_none_cached_tokens(self) -> None:
        with self.assertRaises(TypeError):
            parse_usage_record(rec(cached_tokens=None))

    def test_rejects_negative_values(self) -> None:
        for key in ("input_tokens", "output_tokens", "cached_tokens", "cost_microdollars"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                parse_usage_record(rec(**{key: -1}))

    def test_rejects_cached_exceeding_input(self) -> None:
        with self.assertRaises(ValueError):
            parse_usage_record(rec(input_tokens=5, cached_tokens=6))

    def test_is_frozen(self) -> None:
        usage = parse_usage_record(rec())
        with self.assertRaises(FrozenInstanceError):
            usage.input_tokens = 1  # type: ignore[misc]


class TestTokenUsageDirect(unittest.TestCase):
    def test_direct_construction_validates(self) -> None:
        with self.assertRaises(TypeError):
            TokenUsage("m1", 1.5, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TokenUsage("m1", 1, 0, cached_tokens=2)

    def test_direct_construction_rejects_bad_model(self) -> None:
        with self.assertRaises(ValueError):
            TokenUsage("", 1, 0)
        with self.assertRaises(TypeError):
            TokenUsage(None, 1, 0)  # type: ignore[arg-type]


class TestAggregateUsage(unittest.TestCase):
    def test_empty_input_gives_zero_report(self) -> None:
        report = aggregate_usage([])
        self.assertEqual(report.models, ())
        self.assertEqual(report.total, ModelTotals(model="*"))
        self.assertIsNone(report.cache_hit_ratio)

    def test_empty_generator_gives_zero_report(self) -> None:
        report = aggregate_usage(iter(()))
        self.assertEqual(report.models, ())

    def test_single_record(self) -> None:
        report = aggregate_usage([rec(cached_tokens=25, cost_microdollars=500)])
        self.assertIsInstance(report, UsageReport)
        self.assertEqual(len(report.models), 1)
        m = report.models[0]
        self.assertEqual(m.model, "m1")
        self.assertEqual(m.records, 1)
        self.assertEqual(m.input_tokens, 100)
        self.assertEqual(m.output_tokens, 10)
        self.assertEqual(m.cached_tokens, 25)
        self.assertEqual(m.known_cost_microdollars, 500)
        self.assertEqual(m.unknown_cost_records, 0)
        self.assertEqual(m.cache_hit_ratio, 0.25)
        self.assertEqual(report.total.model, "*")
        self.assertEqual(report.total.input_tokens, m.input_tokens)
        self.assertEqual(report.total.known_cost_microdollars, 500)

    def test_totals_are_sums_across_models(self) -> None:
        report = aggregate_usage(
            [
                rec(model="b", input_tokens=10, output_tokens=1, cost_microdollars=7),
                rec(model="a", input_tokens=20, output_tokens=2, cost_microdollars=11),
                rec(model="b", input_tokens=30, output_tokens=3, cost_microdollars=13),
            ]
        )
        self.assertEqual([m.model for m in report.models], ["a", "b"])
        a, b = report.models
        self.assertEqual((a.records, a.input_tokens, a.known_cost_microdollars), (1, 20, 11))
        self.assertEqual((b.records, b.input_tokens, b.output_tokens), (2, 40, 4))
        self.assertEqual(b.known_cost_microdollars, 20)
        self.assertEqual(report.total.records, 3)
        self.assertEqual(report.total.input_tokens, 60)
        self.assertEqual(report.total.output_tokens, 6)
        self.assertEqual(report.total.known_cost_microdollars, 31)

    def test_output_is_independent_of_input_order(self) -> None:
        records = [
            rec(model="z", cost_microdollars=3),
            rec(model="a", cost_microdollars=5),
            rec(model="m", cost_microdollars=None),
        ]
        self.assertEqual(aggregate_usage(records), aggregate_usage(reversed(records)))

    def test_unknown_cost_is_isolated(self) -> None:
        report = aggregate_usage(
            [
                rec(input_tokens=10, cost_microdollars=100),
                rec(input_tokens=10),
                rec(input_tokens=10, cost_microdollars=None),
            ]
        )
        m = report.models[0]
        self.assertEqual(m.records, 3)
        self.assertEqual(m.input_tokens, 30)
        self.assertEqual(m.known_cost_microdollars, 100)
        self.assertEqual(m.unknown_cost_records, 2)

    def test_all_unknown_cost_gives_zero_known_cost(self) -> None:
        report = aggregate_usage([rec(), rec(model="m2")])
        self.assertEqual(report.total.known_cost_microdollars, 0)
        self.assertEqual(report.total.unknown_cost_records, 2)

    def test_zero_cost_is_known(self) -> None:
        report = aggregate_usage([rec(cost_microdollars=0)])
        self.assertEqual(report.total.unknown_cost_records, 0)
        self.assertEqual(report.total.known_cost_microdollars, 0)

    def test_cache_hit_ratio_per_model_and_total(self) -> None:
        report = aggregate_usage(
            [
                rec(model="a", input_tokens=10, cached_tokens=10),
                rec(model="b", input_tokens=30, cached_tokens=0),
            ]
        )
        self.assertEqual(report.models[0].cache_hit_ratio, 1.0)
        self.assertEqual(report.models[1].cache_hit_ratio, 0.0)
        self.assertEqual(report.cache_hit_ratio, 0.25)

    def test_cache_ratio_none_without_input_tokens(self) -> None:
        report = aggregate_usage([rec(input_tokens=0, output_tokens=5)])
        self.assertIsNone(report.models[0].cache_hit_ratio)
        self.assertIsNone(report.cache_hit_ratio)

    def test_huge_totals_stay_exact(self) -> None:
        big = 10**40
        report = aggregate_usage(
            [
                rec(input_tokens=big, cached_tokens=big, cost_microdollars=big),
                rec(input_tokens=big, cached_tokens=0, cost_microdollars=1),
            ]
        )
        self.assertEqual(report.total.known_cost_microdollars, big + 1)
        self.assertEqual(report.total.input_tokens, 2 * big)
        self.assertEqual(report.cache_hit_ratio, 0.5)

    def test_accepts_token_usage_instances(self) -> None:
        usage = TokenUsage("m1", 4, 1, 2, 9)
        report = aggregate_usage([usage, rec(input_tokens=4, cost_microdollars=1)])
        self.assertEqual(report.total.known_cost_microdollars, 10)
        self.assertEqual(report.total.cached_tokens, 2)

    def test_accepts_tuple_input(self) -> None:
        report = aggregate_usage((rec(),))
        self.assertEqual(report.total.records, 1)

    def test_rejects_non_iterable_records(self) -> None:
        for bad in (None, 5, 1.5):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                aggregate_usage(bad)  # type: ignore[arg-type]

    def test_rejects_string_and_mapping_as_records(self) -> None:
        for bad in ("abc", b"abc", bytearray(b"x"), rec()):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                aggregate_usage(bad)  # type: ignore[arg-type]

    def test_rejects_bad_item_anywhere_in_batch(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage([rec(), None])
        with self.assertRaises(ValueError):
            aggregate_usage([rec(), rec(input_tokens=-1)])
        with self.assertRaises(TypeError):
            aggregate_usage([rec(), ["m1", 1, 2]])

    def test_rejects_list_valued_field_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage([rec(model=["m1"])])
        with self.assertRaises(TypeError):
            aggregate_usage([rec(cost_microdollars=[1])])


if __name__ == "__main__":
    unittest.main()
