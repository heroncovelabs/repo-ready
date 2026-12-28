from fractions import Fraction

import pytest

from repo_ready.d28c_token_meter_101 import (
    ModelPricing,
    ModelUsage,
    UsageRecord,
    UsageReport,
    aggregate_usage,
    parse_record,
)

PRICING = {
    "alpha": ModelPricing(
        input_micros_per_mtok=3_000_000,
        cached_input_micros_per_mtok=300_000,
        output_micros_per_mtok=15_000_000,
    ),
    "beta": ModelPricing(
        input_micros_per_mtok=250_000,
        cached_input_micros_per_mtok=25_000,
        output_micros_per_mtok=1_250_000,
    ),
}


def test_empty_input_yields_empty_report():
    report = aggregate_usage([], PRICING)
    assert report == UsageReport(models=(), total_cost_micros=0, unknown_models=())
    assert report.record_count == 0
    assert report.unknown_record_count == 0
    assert report.input_tokens == 0
    assert report.cache_hit_ratio is None


def test_single_record_exact_cost():
    report = aggregate_usage(
        [UsageRecord("alpha", input_tokens=1_000, output_tokens=500, cached_input_tokens=400)],
        PRICING,
    )
    # 600 * 3 + 400 * 0.3 + 500 * 15 = 1800 + 120 + 7500 microdollars
    assert report.models == (ModelUsage("alpha", 1, 1_000, 400, 500, 9_420),)
    assert report.total_cost_micros == 9_420
    assert report.models[0].cache_hit_ratio == Fraction(2, 5)


def test_aggregates_per_model_sorted_by_name():
    records = [
        UsageRecord("beta", 2_000, 100),
        UsageRecord("alpha", 100, 10, 50),
        UsageRecord("beta", 1_000, 300, 1_000),
        UsageRecord("alpha", 300, 20),
    ]
    report = aggregate_usage(records, PRICING)
    assert [usage.model for usage in report.models] == ["alpha", "beta"]
    alpha, beta = report.models
    assert (alpha.record_count, alpha.input_tokens, alpha.cached_input_tokens, alpha.output_tokens) == (
        2,
        400,
        50,
        30,
    )
    # alpha: 350 * 3 + 50 * 0.3 + 30 * 15 = 1050 + 15 + 450
    assert alpha.cost_micros == 1_515
    # beta: 2000 * 0.25 + 1000 * 0.025 + 400 * 1.25 = 500 + 25 + 500
    assert beta.cost_micros == 1_025
    assert report.total_cost_micros == 2_540
    assert report.record_count == 4
    assert report.input_tokens == 3_400
    assert report.cached_input_tokens == 1_050
    assert report.output_tokens == 430
    assert report.cache_hit_ratio == Fraction(1_050, 3_400)


def test_output_is_independent_of_input_order():
    records = [
        UsageRecord("beta", 7, 3, 1),
        UsageRecord("alpha", 11, 5, 2),
        UsageRecord("gamma", 13, 1),
        UsageRecord("alpha", 17, 9),
    ]
    assert aggregate_usage(records, PRICING) == aggregate_usage(reversed(records), PRICING)


def test_cost_rounds_half_up_once_per_model():
    pricing = {"m": ModelPricing(1, 1, 1)}
    # Each record alone is 0.5 microdollars; summed before rounding.
    report = aggregate_usage([UsageRecord("m", 500_000, 0)] * 3, pricing)
    assert report.models[0].cost_micros == 2  # 1.5 -> 2
    assert aggregate_usage([UsageRecord("m", 500_000, 0)], pricing).total_cost_micros == 1
    assert aggregate_usage([UsageRecord("m", 499_999, 0)], pricing).total_cost_micros == 0


def test_large_counts_stay_exact():
    big = 10**15
    report = aggregate_usage([UsageRecord("alpha", big, big, big)], PRICING)
    assert report.total_cost_micros == big * 300_000 // 1_000_000 + big * 15


def test_unknown_models_are_isolated_from_total():
    records = [
        UsageRecord("alpha", 1_000, 0),
        UsageRecord("zeta", 5_000, 5_000, 2_500),
        UsageRecord("mystery", 10, 10),
        UsageRecord("zeta", 1_000, 0),
    ]
    report = aggregate_usage(records, PRICING)
    assert report.unknown_models == ("mystery", "zeta")
    assert report.total_cost_micros == 3_000
    assert report.unknown_record_count == 3
    zeta = report.models[-1]
    assert zeta == ModelUsage("zeta", 2, 6_000, 2_500, 5_000, None)
    assert zeta.cache_hit_ratio == Fraction(5, 12)


def test_all_unknown_models_total_zero():
    report = aggregate_usage([UsageRecord("x", 1, 1)], {})
    assert report.total_cost_micros == 0
    assert report.unknown_models == ("x",)


def test_zero_tokens_give_zero_cost_and_no_ratio():
    report = aggregate_usage([UsageRecord("alpha", 0, 0)], PRICING)
    assert report.models[0].cost_micros == 0
    assert report.models[0].cache_hit_ratio is None


def test_fully_cached_ratio_is_one():
    report = aggregate_usage([UsageRecord("beta", 40, 0, 40)], PRICING)
    assert report.cache_hit_ratio == 1


def test_mapping_records_are_accepted():
    report = aggregate_usage(
        [
            {"model": "alpha", "input_tokens": 1_000, "output_tokens": 0},
            {"model": "alpha", "input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0},
        ],
        PRICING,
    )
    assert report.models == (ModelUsage("alpha", 2, 1_000, 0, 0, 3_000),)


def test_generator_input_is_consumed_once():
    records = (UsageRecord("alpha", n, 0) for n in (1_000, 2_000))
    assert aggregate_usage(records, PRICING).total_cost_micros == 9_000


def test_parse_record_defaults_cached_tokens():
    assert parse_record({"model": "a", "input_tokens": 3, "output_tokens": 4}) == UsageRecord("a", 3, 4, 0)


@pytest.mark.parametrize(
    "data, message",
    [
        ({"input_tokens": 1, "output_tokens": 1}, "missing keys: model"),
        ({"model": "a"}, "missing keys: input_tokens, output_tokens"),
        ({"model": "a", "input_tokens": 1, "output_tokens": 1, "cost": 3}, "unknown keys: cost"),
    ],
)
def test_parse_record_rejects_bad_keys(data, message):
    with pytest.raises(ValueError, match=message):
        parse_record(data)


def test_parse_record_rejects_non_mapping():
    with pytest.raises(TypeError, match="must be a mapping"):
        parse_record(["alpha", 1, 1])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs, error, message",
    [
        ({"model": 7}, TypeError, "model must be a str"),
        ({"model": ""}, ValueError, "model must be non-empty"),
        ({"model": " alpha"}, ValueError, "surrounding whitespace"),
        ({"input_tokens": -1}, ValueError, "input_tokens must be non-negative"),
        ({"output_tokens": 1.0}, TypeError, "output_tokens must be an int"),
        ({"output_tokens": True}, TypeError, "output_tokens must be an int"),
        ({"cached_input_tokens": "2"}, TypeError, "cached_input_tokens must be an int"),
        ({"cached_input_tokens": 11}, ValueError, "exceeds input_tokens"),
    ],
)
def test_usage_record_validation(kwargs, error, message):
    fields = {"model": "alpha", "input_tokens": 10, "output_tokens": 5, "cached_input_tokens": 0}
    fields.update(kwargs)
    with pytest.raises(error, match=message):
        UsageRecord(**fields)


@pytest.mark.parametrize(
    "args, error",
    [
        ((-1, 0, 0), ValueError),
        ((0, 1.5, 0), TypeError),
        ((0, 0, False), TypeError),
    ],
)
def test_model_pricing_validation(args, error):
    with pytest.raises(error):
        ModelPricing(*args)


def test_malformed_record_reports_its_index():
    records = [UsageRecord("alpha", 1, 1), {"model": "alpha", "input_tokens": -5, "output_tokens": 0}]
    with pytest.raises(ValueError, match=r"record 1: input_tokens must be non-negative"):
        aggregate_usage(records, PRICING)


def test_non_record_item_is_rejected():
    with pytest.raises(TypeError, match=r"record 0: record must be a mapping"):
        aggregate_usage([("alpha", 1, 1)], PRICING)  # type: ignore[list-item]


def test_pricing_must_be_mapping_of_model_pricing():
    with pytest.raises(TypeError, match="pricing must be a mapping"):
        aggregate_usage([], [("alpha", PRICING["alpha"])])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"pricing\['alpha'\] must be a ModelPricing"):
        aggregate_usage([], {"alpha": (1, 2, 3)})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="model must be non-empty"):
        aggregate_usage([], {"": PRICING["alpha"]})


def test_records_are_immutable():
    record = UsageRecord("alpha", 1, 1)
    with pytest.raises(AttributeError):
        record.input_tokens = 2  # type: ignore[misc]
