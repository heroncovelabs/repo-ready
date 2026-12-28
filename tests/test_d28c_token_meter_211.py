import dataclasses
import unittest

from repo_ready.d28c_token_meter_211 import (
    MICRODOLLARS_PER_USD,
    ModelPrice,
    UsageRecord,
    aggregate_usage,
    record_cost,
)

GPT = "gpt-alpha"
CLAUDE = "claude-beta"
PRICE = ModelPrice(GPT, input_per_mtok=2_500_000, output_per_mtok=10_000_000,
                   cached_input_per_mtok=1_250_000)


class TestModelPrice(unittest.TestCase):
    def test_valid_price(self) -> None:
        self.assertEqual(PRICE.input_per_mtok, 2_500_000)
        self.assertEqual(PRICE.cached_input_per_mtok, 1_250_000)

    def test_cached_rate_optional(self) -> None:
        self.assertIsNone(ModelPrice("m", 1, 1).cached_input_per_mtok)

    def test_rejects_non_str_model(self) -> None:
        with self.assertRaises(TypeError):
            ModelPrice(["m"], 1, 1)  # type: ignore[arg-type]

    def test_rejects_blank_model(self) -> None:
        with self.assertRaises(ValueError):
            ModelPrice("   ", 1, 1)

    def test_rejects_bool_rate(self) -> None:
        with self.assertRaises(TypeError):
            ModelPrice("m", True, 1)  # type: ignore[arg-type]

    def test_rejects_float_rate(self) -> None:
        with self.assertRaises(TypeError):
            ModelPrice("m", 1.5, 1)  # type: ignore[arg-type]

    def test_rejects_negative_rate(self) -> None:
        with self.assertRaises(ValueError):
            ModelPrice("m", 1, -1)

    def test_rejects_bad_cached_rate(self) -> None:
        with self.assertRaises(TypeError):
            ModelPrice("m", 1, 1, cached_input_per_mtok="0")  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            PRICE.input_per_mtok = 1  # type: ignore[misc]


class TestUsageRecordValidation(unittest.TestCase):
    def test_defaults(self) -> None:
        record = UsageRecord(GPT, 10, 5)
        self.assertEqual(record.cached_input_tokens, 0)
        self.assertIsNone(record.cost_microdollars)

    def test_cached_equal_to_input_is_allowed(self) -> None:
        self.assertEqual(UsageRecord(GPT, 10, 0, cached_input_tokens=10).cached_input_tokens, 10)

    def test_zero_tokens_allowed(self) -> None:
        self.assertEqual(UsageRecord(GPT, 0, 0).input_tokens, 0)

    def test_rejects_cached_above_input(self) -> None:
        with self.assertRaises(ValueError):
            UsageRecord(GPT, 10, 0, cached_input_tokens=11)

    def test_rejects_non_str_model(self) -> None:
        with self.assertRaises(TypeError):
            UsageRecord(None, 1, 1)  # type: ignore[arg-type]

    def test_rejects_empty_model(self) -> None:
        with self.assertRaises(ValueError):
            UsageRecord("", 1, 1)

    def test_rejects_bool_tokens(self) -> None:
        with self.assertRaises(TypeError):
            UsageRecord(GPT, True, 1)  # type: ignore[arg-type]

    def test_rejects_float_tokens(self) -> None:
        with self.assertRaises(TypeError):
            UsageRecord(GPT, 1.0, 1)  # type: ignore[arg-type]

    def test_rejects_string_output_tokens(self) -> None:
        with self.assertRaises(TypeError):
            UsageRecord(GPT, 1, "1")  # type: ignore[arg-type]

    def test_rejects_negative_input(self) -> None:
        with self.assertRaises(ValueError):
            UsageRecord(GPT, -1, 0)

    def test_rejects_negative_output(self) -> None:
        with self.assertRaises(ValueError):
            UsageRecord(GPT, 0, -1)

    def test_rejects_negative_cached(self) -> None:
        with self.assertRaises(ValueError):
            UsageRecord(GPT, 1, 1, cached_input_tokens=-1)

    def test_rejects_bool_cost(self) -> None:
        with self.assertRaises(TypeError):
            UsageRecord(GPT, 1, 1, cost_microdollars=True)  # type: ignore[arg-type]

    def test_rejects_negative_cost(self) -> None:
        with self.assertRaises(ValueError):
            UsageRecord(GPT, 1, 1, cost_microdollars=-1)

    def test_huge_int_tokens_are_exact(self) -> None:
        big = 10**400
        record = UsageRecord(GPT, big, 0, cached_input_tokens=big // 2)
        self.assertEqual(record.input_tokens, big)


class TestRecordCost(unittest.TestCase):
    def test_reported_cost_wins_over_price(self) -> None:
        record = UsageRecord(GPT, 1_000_000, 0, cost_microdollars=7)
        self.assertEqual(record_cost(record, PRICE), 7)

    def test_reported_cost_without_price(self) -> None:
        self.assertEqual(record_cost(UsageRecord(CLAUDE, 1, 1, cost_microdollars=0)), 0)

    def test_unknown_without_price_or_reported(self) -> None:
        self.assertIsNone(record_cost(UsageRecord(GPT, 10, 10)))

    def test_priced_exact_million(self) -> None:
        # 1M uncached input at 2.5 USD/Mtok = 2.5 USD = 2_500_000 microdollars.
        self.assertEqual(record_cost(UsageRecord(GPT, 1_000_000, 0), PRICE), 2_500_000)

    def test_priced_mixed_cached_and_output(self) -> None:
        record = UsageRecord(GPT, 1_000_000, 1_000_000, cached_input_tokens=400_000)
        # uncached 600k * 2_500_000 + cached 400k * 1_250_000 + out 1M * 10_000_000
        expected = (600_000 * 2_500_000 + 400_000 * 1_250_000 + 10_000_000 * 1_000_000) // 1_000_000
        self.assertEqual(record_cost(record, PRICE), expected)

    def test_cached_rate_defaults_to_input_rate(self) -> None:
        price = ModelPrice(CLAUDE, input_per_mtok=3, output_per_mtok=0)
        record = UsageRecord(CLAUDE, 1_000_000, 0, cached_input_tokens=1_000_000)
        self.assertEqual(record_cost(record, price), 3)

    def test_rounds_half_up(self) -> None:
        price = ModelPrice(CLAUDE, input_per_mtok=1, output_per_mtok=0)
        self.assertEqual(record_cost(UsageRecord(CLAUDE, 499_999, 0), price), 0)
        self.assertEqual(record_cost(UsageRecord(CLAUDE, 500_000, 0), price), 1)
        self.assertEqual(record_cost(UsageRecord(CLAUDE, 1_500_000, 0), price), 2)

    def test_zero_tokens_cost_zero(self) -> None:
        self.assertEqual(record_cost(UsageRecord(GPT, 0, 0), PRICE), 0)

    def test_rejects_non_record(self) -> None:
        with self.assertRaises(TypeError):
            record_cost({"model": GPT})  # type: ignore[arg-type]

    def test_rejects_non_price(self) -> None:
        with self.assertRaises(TypeError):
            record_cost(UsageRecord(GPT, 1, 1), {"input": 1})  # type: ignore[arg-type]

    def test_rejects_mismatched_price_model(self) -> None:
        with self.assertRaises(ValueError):
            record_cost(UsageRecord(CLAUDE, 1, 1), PRICE)

    def test_huge_tokens_stay_exact(self) -> None:
        price = ModelPrice(CLAUDE, input_per_mtok=10**30, output_per_mtok=0)
        record = UsageRecord(CLAUDE, 10**12, 0)
        self.assertEqual(record_cost(record, price), 10**30 * 10**12 // 10**6)


class TestAggregateEmptyAndErrors(unittest.TestCase):
    def test_empty_records(self) -> None:
        summary = aggregate_usage([])
        self.assertEqual(summary.models, ())
        self.assertEqual(summary.records, 0)
        self.assertEqual(summary.cost_microdollars, 0)
        self.assertIsNone(summary.cache_hit_ratio)
        self.assertEqual(summary.unknown_cost_models, ())

    def test_empty_generator(self) -> None:
        self.assertEqual(aggregate_usage(r for r in []).records, 0)

    def test_empty_prices_mapping_allowed(self) -> None:
        self.assertEqual(aggregate_usage([], prices={}).records, 0)

    def test_rejects_none_records(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage(None)  # type: ignore[arg-type]

    def test_rejects_string_records(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage("abc")  # type: ignore[arg-type]

    def test_rejects_mapping_records(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage({GPT: UsageRecord(GPT, 1, 1)})  # type: ignore[arg-type]

    def test_rejects_non_iterable_records(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage(42)  # type: ignore[arg-type]

    def test_rejects_dict_record_entry(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage([{"model": GPT}])  # type: ignore[list-item]

    def test_rejects_list_entry_without_crashing_on_hash(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage([[GPT, 1, 1]])  # type: ignore[list-item]

    def test_error_names_bad_index(self) -> None:
        with self.assertRaisesRegex(TypeError, r"records\[1\]"):
            aggregate_usage([UsageRecord(GPT, 1, 1), None])  # type: ignore[list-item]

    def test_rejects_prices_not_mapping(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage([], prices=[PRICE])  # type: ignore[arg-type]

    def test_rejects_non_str_price_key(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage([], prices={1: PRICE})  # type: ignore[dict-item]

    def test_rejects_non_price_value(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_usage([], prices={GPT: (1, 2)})  # type: ignore[dict-item]

    def test_rejects_price_key_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_usage([], prices={CLAUDE: PRICE})


class TestAggregateTotals(unittest.TestCase):
    def test_per_model_totals_and_ratio(self) -> None:
        records = [
            UsageRecord(GPT, 100, 10, cached_input_tokens=25, cost_microdollars=100),
            UsageRecord(GPT, 300, 30, cached_input_tokens=75, cost_microdollars=300),
        ]
        summary = aggregate_usage(records)
        self.assertEqual(len(summary.models), 1)
        m = summary.models[0]
        self.assertEqual(m.model, GPT)
        self.assertEqual(m.records, 2)
        self.assertEqual(m.input_tokens, 400)
        self.assertEqual(m.output_tokens, 40)
        self.assertEqual(m.cached_input_tokens, 100)
        self.assertEqual(m.cache_hit_ratio, 0.25)
        self.assertEqual(m.cost_microdollars, 400)
        self.assertEqual(m.unknown_cost_records, 0)

    def test_models_sorted_by_name(self) -> None:
        records = [
            UsageRecord("zeta", 1, 1, cost_microdollars=1),
            UsageRecord("alpha", 1, 1, cost_microdollars=1),
            UsageRecord("mid", 1, 1, cost_microdollars=1),
        ]
        self.assertEqual([m.model for m in aggregate_usage(records).models],
                         ["alpha", "mid", "zeta"])

    def test_input_order_does_not_change_result(self) -> None:
        a = UsageRecord(GPT, 5, 1, cost_microdollars=3)
        b = UsageRecord(CLAUDE, 7, 2, cost_microdollars=4)
        self.assertEqual(aggregate_usage([a, b]), aggregate_usage([b, a]))

    def test_overall_totals(self) -> None:
        records = [
            UsageRecord(GPT, 10, 2, cached_input_tokens=5, cost_microdollars=11),
            UsageRecord(CLAUDE, 30, 4, cached_input_tokens=0, cost_microdollars=22),
        ]
        summary = aggregate_usage(records)
        self.assertEqual(summary.records, 2)
        self.assertEqual(summary.input_tokens, 40)
        self.assertEqual(summary.output_tokens, 6)
        self.assertEqual(summary.cached_input_tokens, 5)
        self.assertEqual(summary.cache_hit_ratio, 5 / 40)
        self.assertEqual(summary.cost_microdollars, 33)

    def test_zero_input_ratio_is_none(self) -> None:
        summary = aggregate_usage([UsageRecord(GPT, 0, 9, cost_microdollars=1)])
        self.assertIsNone(summary.models[0].cache_hit_ratio)
        self.assertIsNone(summary.cache_hit_ratio)

    def test_full_cache_ratio_is_one(self) -> None:
        summary = aggregate_usage([UsageRecord(GPT, 8, 0, 8, cost_microdollars=0)])
        self.assertEqual(summary.cache_hit_ratio, 1.0)

    def test_priced_records_use_price_table(self) -> None:
        records = [UsageRecord(GPT, 1_000_000, 0), UsageRecord(GPT, 1_000_000, 0)]
        summary = aggregate_usage(records, prices={GPT: PRICE})
        self.assertEqual(summary.cost_microdollars, 5_000_000)
        self.assertEqual(summary.unknown_cost_records, 0)

    def test_reported_cost_beats_price_in_aggregate(self) -> None:
        record = UsageRecord(GPT, 1_000_000, 0, cost_microdollars=1)
        self.assertEqual(aggregate_usage([record], prices={GPT: PRICE}).cost_microdollars, 1)

    def test_huge_totals_are_exact(self) -> None:
        big = 10**40
        records = [UsageRecord(GPT, big, 0, cost_microdollars=big)] * 3
        summary = aggregate_usage(records)
        self.assertEqual(summary.cost_microdollars, 3 * big)
        self.assertEqual(summary.input_tokens, 3 * big)

    def test_usd_text_is_exact(self) -> None:
        summary = aggregate_usage([UsageRecord(GPT, 1, 0, cost_microdollars=2_500_007)])
        self.assertEqual(summary.cost_usd_text, "$2.500007")
        self.assertEqual(MICRODOLLARS_PER_USD, 1_000_000)

    def test_usd_text_zero(self) -> None:
        self.assertEqual(aggregate_usage([]).cost_usd_text, "$0.000000")


class TestUnknownCostIsolation(unittest.TestCase):
    def test_unknown_record_excluded_from_cost_but_tokens_counted(self) -> None:
        records = [
            UsageRecord(GPT, 100, 10, cost_microdollars=50),
            UsageRecord(GPT, 900, 90),  # unknown cost, no price
        ]
        summary = aggregate_usage(records)
        m = summary.models[0]
        self.assertEqual(m.cost_microdollars, 50)
        self.assertEqual(m.unknown_cost_records, 1)
        self.assertEqual(m.input_tokens, 1000)
        self.assertEqual(m.output_tokens, 100)

    def test_unknown_isolated_per_model(self) -> None:
        records = [
            UsageRecord(GPT, 1, 1, cost_microdollars=5),
            UsageRecord(CLAUDE, 1, 1),
        ]
        summary = aggregate_usage(records)
        self.assertEqual(summary.cost_microdollars, 5)
        self.assertEqual(summary.unknown_cost_records, 1)
        self.assertEqual(summary.unknown_cost_models, (CLAUDE,))

    def test_no_unknown_models_when_all_known(self) -> None:
        summary = aggregate_usage([UsageRecord(GPT, 1, 1, cost_microdollars=5)])
        self.assertEqual(summary.unknown_cost_models, ())
        self.assertEqual(summary.unknown_cost_records, 0)

    def test_all_unknown_gives_zero_cost(self) -> None:
        summary = aggregate_usage([UsageRecord(GPT, 4, 4), UsageRecord(GPT, 4, 4)])
        self.assertEqual(summary.cost_microdollars, 0)
        self.assertEqual(summary.unknown_cost_records, 2)
        self.assertEqual(summary.models[0].input_tokens, 8)

    def test_price_for_other_model_does_not_price_record(self) -> None:
        summary = aggregate_usage([UsageRecord(CLAUDE, 1, 1)], prices={GPT: PRICE})
        self.assertEqual(summary.unknown_cost_models, (CLAUDE,))

    def test_zero_cost_is_known_not_unknown(self) -> None:
        summary = aggregate_usage([UsageRecord(GPT, 1, 1, cost_microdollars=0)])
        self.assertEqual(summary.unknown_cost_records, 0)


if __name__ == "__main__":
    unittest.main()
