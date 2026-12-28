from fractions import Fraction

import pytest

from repo_ready.d28c_token_meter_181 import (
    ModelUsage,
    TokenPrice,
    UsageRecord,
    UsageReport,
    aggregate_usage,
    parse_usage_record,
)

PRICES = {
    "alpha": TokenPrice(input_per_mtok=3_000_000, cached_input_per_mtok=300_000, output_per_mtok=15_000_000),
    "beta": TokenPrice(input_per_mtok=150_000, cached_input_per_mtok=75_000, output_per_mtok=600_000),
}


def test_empty_input_yields_empty_report():
    report = aggregate_usage([], PRICES)
    assert report == UsageReport(priced=(), unknown=())
    assert report.total_cost_microdollars == 0
    assert report.unknown_models == ()
    assert report.cache_hit_ratio is None


def test_single_record_cost_is_exact():
    report = aggregate_usage(
        [UsageRecord("alpha", input_tokens=1000, output_tokens=200, cached_input_tokens=400)], PRICES
    )
    # 600 * 3 + 400 * 0.3 + 200 * 15 = 1800 + 120 + 3000 microdollars
    assert report.priced == (
        ModelUsage("alpha", records=1, input_tokens=1000, cached_input_tokens=400, output_tokens=200, cost_microdollars=4920),
    )
    assert report.total_cost_microdollars == 4920
    assert report.priced[0].cache_hit_ratio == Fraction(2, 5)


def test_records_are_aggregated_per_model_and_sorted():
    records = [
        UsageRecord("beta", 10, 5),
        UsageRecord("alpha", 100, 10, 50),
        UsageRecord("beta", 30, 15, 10),
        UsageRecord("alpha", 100, 0, 50),
    ]
    report = aggregate_usage(records, PRICES)
    assert [usage.model for usage in report.priced] == ["alpha", "beta"]
    alpha, beta = report.priced
    assert (alpha.records, alpha.input_tokens, alpha.cached_input_tokens, alpha.output_tokens) == (2, 200, 100, 10)
    assert (beta.records, beta.input_tokens, beta.cached_input_tokens, beta.output_tokens) == (2, 40, 10, 20)
    # alpha: 100*3 + 100*0.3 + 10*15 = 480; beta: 30*0.15 + 10*0.075 + 20*0.6 = 17.25 -> 17
    assert alpha.cost_microdollars == 480
    assert beta.cost_microdollars == 17
    assert report.total_cost_microdollars == 497


def test_ordering_is_independent_of_input_order():
    records = [UsageRecord("beta", 10, 5), UsageRecord("zeta", 1, 1), UsageRecord("alpha", 1, 1), UsageRecord("gamma", 1, 1)]
    forward = aggregate_usage(records, PRICES)
    backward = aggregate_usage(list(reversed(records)), PRICES)
    assert forward == backward
    assert forward.unknown_models == ("gamma", "zeta")


def test_unknown_cost_models_are_isolated():
    records = [UsageRecord("alpha", 1000, 0), UsageRecord("mystery", 5000, 7000, 2500)]
    report = aggregate_usage(records, PRICES)
    assert [usage.model for usage in report.priced] == ["alpha"]
    assert report.unknown == (
        ModelUsage("mystery", records=1, input_tokens=5000, cached_input_tokens=2500, output_tokens=7000, cost_microdollars=None),
    )
    assert report.unknown_models == ("mystery",)
    assert report.total_cost_microdollars == 3000
    assert report.unknown[0].cache_hit_ratio == Fraction(1, 2)


def test_only_unknown_models_total_zero():
    report = aggregate_usage([UsageRecord("mystery", 10, 10)], {})
    assert report.priced == ()
    assert report.total_cost_microdollars == 0
    assert report.unknown_models == ("mystery",)


def test_overall_cache_hit_ratio_spans_priced_and_unknown():
    records = [UsageRecord("alpha", 100, 0, 25), UsageRecord("mystery", 300, 0, 75)]
    assert aggregate_usage(records, PRICES).cache_hit_ratio == Fraction(1, 4)


def test_zero_input_tokens_ratio_is_none():
    report = aggregate_usage([UsageRecord("alpha", 0, 10)], PRICES)
    assert report.priced[0].cache_hit_ratio is None
    assert report.cache_hit_ratio is None
    assert report.priced[0].cost_microdollars == 150


def test_full_cache_hit_ratio_is_one():
    report = aggregate_usage([UsageRecord("alpha", 10, 0, 10)], PRICES)
    assert report.priced[0].cache_hit_ratio == Fraction(1)
    assert report.priced[0].cost_microdollars == 3


@pytest.mark.parametrize(
    ("output_tokens", "expected"),
    [(0, 0), (1, 1), (2, 1), (3, 2), (4, 2)],
)
def test_rounding_is_half_up(output_tokens, expected):
    prices = {"m": TokenPrice(0, 0, 500_000)}  # 0.5 microdollar per output token
    report = aggregate_usage([UsageRecord("m", 0, output_tokens)], prices)
    assert report.priced[0].cost_microdollars == expected


def test_rounding_happens_once_per_model():
    prices = {"m": TokenPrice(0, 0, 400_000)}  # 0.4 microdollar per output token
    report = aggregate_usage([UsageRecord("m", 0, 1)] * 5, prices)
    assert report.priced[0].cost_microdollars == 2


def test_large_values_stay_exact():
    big = 10**15
    prices = {"m": TokenPrice(1, 1, 1)}
    report = aggregate_usage([UsageRecord("m", big, big, big)], prices)
    assert report.priced[0].cost_microdollars == 2 * big // 1_000_000
    assert isinstance(report.total_cost_microdollars, int)


def test_zero_price_model_is_priced_not_unknown():
    report = aggregate_usage([UsageRecord("free", 10, 10)], {"free": TokenPrice(0, 0, 0)})
    assert report.priced[0].cost_microdollars == 0
    assert report.unknown == ()


def test_accepts_generator_of_records():
    report = aggregate_usage((UsageRecord("alpha", 1, 0) for _ in range(3)), PRICES)
    assert report.priced[0].records == 3


def test_parse_usage_record_happy_path():
    assert parse_usage_record({"model": "alpha", "input_tokens": 5, "output_tokens": 2}) == UsageRecord("alpha", 5, 2, 0)
    assert parse_usage_record(
        {"model": "alpha", "input_tokens": 5, "output_tokens": 2, "cached_input_tokens": 3}
    ) == UsageRecord("alpha", 5, 2, 3)


def test_parse_usage_record_rejects_missing_keys():
    with pytest.raises(ValueError, match="missing keys: input_tokens, output_tokens"):
        parse_usage_record({"model": "alpha"})


def test_parse_usage_record_rejects_unknown_keys():
    with pytest.raises(ValueError, match="unknown keys: extra"):
        parse_usage_record({"model": "alpha", "input_tokens": 1, "output_tokens": 1, "extra": 1})


def test_parse_usage_record_rejects_non_mapping():
    with pytest.raises(TypeError, match="must be a mapping"):
        parse_usage_record([("model", "alpha")])  # type: ignore[arg-type]


def test_parse_usage_record_validates_values():
    with pytest.raises(TypeError, match="input_tokens must be an int"):
        parse_usage_record({"model": "alpha", "input_tokens": "5", "output_tokens": 2})


@pytest.mark.parametrize("model", ["", "   "])
def test_record_rejects_blank_model(model):
    with pytest.raises(ValueError, match="non-empty"):
        UsageRecord(model, 1, 1)


def test_record_rejects_non_string_model():
    with pytest.raises(TypeError, match="model must be a str"):
        UsageRecord(42, 1, 1)  # type: ignore[arg-type]


@pytest.mark.parametrize("field", ["input_tokens", "output_tokens", "cached_input_tokens"])
@pytest.mark.parametrize("value", [1.0, True, None, "1"])
def test_record_rejects_non_int_counts(field, value):
    kwargs = {"model": "alpha", "input_tokens": 1, "output_tokens": 1, "cached_input_tokens": 0, field: value}
    with pytest.raises(TypeError, match=f"{field} must be an int"):
        UsageRecord(**kwargs)


@pytest.mark.parametrize("field", ["input_tokens", "output_tokens", "cached_input_tokens"])
def test_record_rejects_negative_counts(field):
    kwargs = {"model": "alpha", "input_tokens": 1, "output_tokens": 1, "cached_input_tokens": 0, field: -1}
    with pytest.raises(ValueError, match=f"{field} must be non-negative"):
        UsageRecord(**kwargs)


def test_record_rejects_cached_exceeding_input():
    with pytest.raises(ValueError, match="exceeds"):
        UsageRecord("alpha", input_tokens=5, output_tokens=0, cached_input_tokens=6)


@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_price_rejects_invalid_values(value):
    with pytest.raises((TypeError, ValueError)):
        TokenPrice(value, 0, 0)


def test_aggregate_rejects_non_record_items():
    with pytest.raises(TypeError, match="record 1 must be a UsageRecord"):
        aggregate_usage([UsageRecord("alpha", 1, 1), {"model": "alpha"}], PRICES)  # type: ignore[list-item]


def test_aggregate_rejects_invalid_prices():
    with pytest.raises(TypeError, match="prices must be a mapping"):
        aggregate_usage([], [("alpha", PRICES["alpha"])])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be a TokenPrice"):
        aggregate_usage([], {"alpha": 3})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="non-empty"):
        aggregate_usage([], {"": PRICES["alpha"]})


def test_results_are_immutable():
    report = aggregate_usage([UsageRecord("alpha", 1, 1)], PRICES)
    with pytest.raises(AttributeError):
        report.priced[0].cost_microdollars = 0  # type: ignore[misc]
