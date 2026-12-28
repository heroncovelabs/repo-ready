import dataclasses
import unittest

from repo_ready.d28c_token_meter_081 import (
    ModelUsage,
    UsageRecord,
    UsageSummary,
    aggregate_usage,
    cache_hit_ratio,
)


def rec(
    model: str = "alpha",
    prompt: int = 10,
    cached: int = 0,
    completion: int = 5,
    cost: int | None = 100,
) -> UsageRecord:
    return UsageRecord(model, prompt, cached, completion, cost)


class TestUsageRecordValidation(unittest.TestCase):
    def test_valid_record_is_kept_as_given(self) -> None:
        r = rec(model="m", prompt=7, cached=3, completion=2, cost=0)
        self.assertEqual((r.model, r.prompt_tokens, r.cached_prompt_tokens), ("m", 7, 3))
        self.assertEqual((r.completion_tokens, r.cost_microdollars), (2, 0))

    def test_unknown_cost_is_allowed(self) -> None:
        self.assertIsNone(rec(cost=None).cost_microdollars)

    def test_model_must_be_str(self) -> None:
        for model in (None, 1, b"m", ["m"]):
            with self.subTest(model=model):
                with self.assertRaises(TypeError):
                    rec(model=model)

    def test_model_must_not_be_blank(self) -> None:
        for model in ("", "   ", "\t\n"):
            with self.subTest(model=model):
                with self.assertRaises(ValueError):
                    rec(model=model)

    def test_token_fields_must_be_int(self) -> None:
        for value in (1.0, "1", None, [1], True):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    rec(prompt=value)
                with self.assertRaises(TypeError):
                    rec(cached=value)
                with self.assertRaises(TypeError):
                    rec(completion=value)

    def test_token_fields_must_not_be_negative(self) -> None:
        with self.assertRaises(ValueError):
            rec(prompt=-1)
        with self.assertRaises(ValueError):
            rec(cached=-1)
        with self.assertRaises(ValueError):
            rec(completion=-1)

    def test_cached_tokens_cannot_exceed_prompt_tokens(self) -> None:
        with self.assertRaises(ValueError):
            rec(prompt=5, cached=6)
        self.assertEqual(rec(prompt=5, cached=5).cached_prompt_tokens, 5)

    def test_cost_must_be_int_or_none(self) -> None:
        for cost in (1.5, "1", True, [1]):
            with self.subTest(cost=cost):
                with self.assertRaises(TypeError):
                    rec(cost=cost)

    def test_cost_must_not_be_negative(self) -> None:
        with self.assertRaises(ValueError):
            rec(cost=-1)

    def test_huge_integers_are_accepted_exactly(self) -> None:
        big = 10**40
        r = rec(prompt=big, cached=big, completion=big, cost=big)
        self.assertEqual(r.cost_microdollars, big)

    def test_record_is_frozen(self) -> None:
        r = rec()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.model = "other"  # type: ignore[misc]


class TestCacheHitRatio(unittest.TestCase):
    def test_ratio(self) -> None:
        self.assertEqual(cache_hit_ratio(1, 4), 0.25)
        self.assertEqual(cache_hit_ratio(0, 4), 0.0)
        self.assertEqual(cache_hit_ratio(4, 4), 1.0)

    def test_no_prompt_tokens_gives_none(self) -> None:
        self.assertIsNone(cache_hit_ratio(0, 0))

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            cache_hit_ratio(1.0, 4)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            cache_hit_ratio(True, 4)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            cache_hit_ratio(-1, 4)
        with self.assertRaises(ValueError):
            cache_hit_ratio(5, 4)


class TestAggregateEmpty(unittest.TestCase):
    def test_empty_list_gives_empty_summary(self) -> None:
        s = aggregate_usage([])
        self.assertEqual(s, UsageSummary(models=()))
        self.assertEqual(s.record_count, 0)
        self.assertEqual(s.cost_microdollars, 0)
        self.assertEqual(s.unknown_cost_records, 0)
        self.assertIsNone(s.cache_hit_ratio)

    def test_empty_tuple_and_generator_are_accepted(self) -> None:
        self.assertEqual(aggregate_usage(()).models, ())
        self.assertEqual(aggregate_usage(x for x in []).models, ())


class TestAggregateTotals(unittest.TestCase):
    def test_single_model_totals(self) -> None:
        s = aggregate_usage([
            rec(prompt=10, cached=4, completion=3, cost=500),
            rec(prompt=20, cached=0, completion=7, cost=1_250),
        ])
        self.assertEqual(len(s.models), 1)
        row = s.models[0]
        self.assertEqual(row.model, "alpha")
        self.assertEqual(row.record_count, 2)
        self.assertEqual(row.prompt_tokens, 30)
        self.assertEqual(row.cached_prompt_tokens, 4)
        self.assertEqual(row.completion_tokens, 10)
        self.assertEqual(row.cost_microdollars, 1_750)
        self.assertEqual(row.unknown_cost_records, 0)
        self.assertAlmostEqual(row.cache_hit_ratio, 4 / 30)

    def test_costs_are_exact_integers_not_floats(self) -> None:
        big = 2**70 + 1
        s = aggregate_usage([rec(cost=big), rec(cost=big), rec(cost=1)])
        self.assertIs(type(s.cost_microdollars), int)
        self.assertEqual(s.cost_microdollars, 2 * big + 1)

    def test_zero_cost_is_known(self) -> None:
        s = aggregate_usage([rec(cost=0)])
        self.assertEqual(s.models[0].cost_microdollars, 0)
        self.assertEqual(s.models[0].unknown_cost_records, 0)

    def test_multiple_models_are_separate_and_sorted(self) -> None:
        s = aggregate_usage([
            rec(model="zeta", cost=3),
            rec(model="alpha", cost=1),
            rec(model="mid", cost=2),
            rec(model="alpha", cost=10),
        ])
        self.assertEqual([m.model for m in s.models], ["alpha", "mid", "zeta"])
        self.assertEqual([m.cost_microdollars for m in s.models], [11, 2, 3])
        self.assertEqual([m.record_count for m in s.models], [2, 1, 1])

    def test_overall_totals_sum_rows(self) -> None:
        s = aggregate_usage([
            rec(model="a", prompt=10, cached=5, completion=1, cost=100),
            rec(model="b", prompt=30, cached=5, completion=2, cost=None),
            rec(model="b", prompt=0, cached=0, completion=3, cost=7),
        ])
        self.assertEqual(s.record_count, 3)
        self.assertEqual(s.prompt_tokens, 40)
        self.assertEqual(s.cached_prompt_tokens, 10)
        self.assertEqual(s.completion_tokens, 6)
        self.assertEqual(s.cost_microdollars, 107)
        self.assertEqual(s.unknown_cost_records, 1)
        self.assertEqual(s.cache_hit_ratio, 0.25)

    def test_model_row_without_prompt_tokens_has_no_ratio(self) -> None:
        s = aggregate_usage([rec(prompt=0, cached=0)])
        self.assertIsNone(s.models[0].cache_hit_ratio)
        self.assertIsNone(s.cache_hit_ratio)

    def test_model_usage_is_a_row_type(self) -> None:
        s = aggregate_usage([rec()])
        self.assertIsInstance(s.models[0], ModelUsage)
        self.assertIsInstance(s, UsageSummary)

    def test_output_is_deterministic_regardless_of_input_order(self) -> None:
        records = [rec(model="b", cost=1), rec(model="a", cost=2), rec(model="c", cost=None)]
        self.assertEqual(aggregate_usage(records), aggregate_usage(list(reversed(records))))


class TestUnknownCostIsolation(unittest.TestCase):
    def test_unknown_cost_does_not_add_to_cost(self) -> None:
        s = aggregate_usage([rec(cost=None, prompt=50, completion=50), rec(cost=9)])
        self.assertEqual(s.cost_microdollars, 9)
        self.assertEqual(s.unknown_cost_records, 1)

    def test_unknown_cost_tokens_are_still_counted(self) -> None:
        s = aggregate_usage([rec(prompt=12, cached=2, completion=4, cost=None)])
        row = s.models[0]
        self.assertEqual((row.prompt_tokens, row.cached_prompt_tokens, row.completion_tokens),
                         (12, 2, 4))
        self.assertEqual(row.record_count, 1)
        self.assertEqual(row.cost_microdollars, 0)
        self.assertEqual(row.unknown_cost_records, 1)

    def test_unknown_cost_is_counted_per_model(self) -> None:
        s = aggregate_usage([
            rec(model="a", cost=None),
            rec(model="a", cost=None),
            rec(model="b", cost=4),
        ])
        self.assertEqual([m.unknown_cost_records for m in s.models], [2, 0])
        self.assertEqual(s.unknown_cost_records, 2)

    def test_model_with_only_unknown_costs_totals_zero(self) -> None:
        s = aggregate_usage([rec(model="x", cost=None)])
        self.assertEqual(s.models[0].cost_microdollars, 0)
        self.assertEqual(s.cost_microdollars, 0)


class TestAggregateInvalidInput(unittest.TestCase):
    def test_none_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage(None)  # type: ignore[arg-type]

    def test_non_iterable_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage(42)  # type: ignore[arg-type]

    def test_string_and_bytes_are_rejected(self) -> None:
        for value in ("abc", b"abc", bytearray(b"x")):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    aggregate_usage(value)  # type: ignore[arg-type]

    def test_non_record_items_are_rejected(self) -> None:
        bad_items = [
            {"model": "a"},
            ("a", 1, 0, 0, 0),
            ["unhashable", "list"],
            None,
            1,
        ]
        for item in bad_items:
            with self.subTest(item=item):
                with self.assertRaises(TypeError):
                    aggregate_usage([rec(), item])

    def test_subclass_of_record_is_rejected(self) -> None:
        class Sub(UsageRecord):
            pass

        with self.assertRaises(TypeError):
            aggregate_usage([Sub("a", 1, 0, 0, 0)])

    def test_bad_record_fails_whole_call(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage([rec(), "not a record"])


if __name__ == "__main__":
    unittest.main()
