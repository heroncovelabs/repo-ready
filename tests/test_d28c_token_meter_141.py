import pytest

from repo_ready.d28c_token_meter_141 import (
    MeterReport,
    ModelPrice,
    ModelUsage,
    TokenMeterError,
    UsageRecord,
    cache_hit_ratio,
    meter_usage,
    parse_record,
)

PRICES = {
    "m-large": ModelPrice(input_rate=3_000_000, cached_input_rate=300_000, output_rate=15_000_000),
    "m-small": ModelPrice(input_rate=250_000, cached_input_rate=25_000, output_rate=1_250_000),
}


def _raw(model="m-large", input_tokens=1200, cached=200, output=300):
    return {
        "model": model,
        "input_tokens": input_tokens,
        "cached_input_tokens": cached,
        "output_tokens": output,
    }


def test_single_record_exact_cost():
    report = meter_usage([_raw()], PRICES)
    (usage,) = report.models
    # 1000 uncached * 3.0 + 200 cached * 0.3 + 300 output * 15.0 microdollars/token.
    assert usage == ModelUsage(
        model="m-large",
        records=1,
        input_tokens=1200,
        cached_input_tokens=200,
        output_tokens=300,
        cache_hit_ratio=200 / 1200,
        cost_microdollars=7560,
    )
    assert report.total_cost_microdollars == 7560
    assert report.unknown_models == ()


def test_aggregates_per_model_and_totals():
    records = [
        _raw("m-small", 1000, 0, 100),
        _raw("m-large", 1200, 200, 300),
        _raw("m-small", 3000, 1000, 400),
    ]
    report = meter_usage(records, PRICES)
    assert [u.model for u in report.models] == ["m-large", "m-small"]
    small = report.models[1]
    assert small.records == 2
    assert (small.input_tokens, small.cached_input_tokens, small.output_tokens) == (4000, 1000, 500)
    # 3000 * 0.25 + 1000 * 0.025 + 500 * 1.25 = 750 + 25 + 625
    assert small.cost_microdollars == 1400
    assert small.cache_hit_ratio == 0.25
    assert report.record_count == 3
    assert report.input_tokens == 5200
    assert report.cached_input_tokens == 1200
    assert report.output_tokens == 800
    assert report.cache_hit_ratio == 1200 / 5200
    assert report.total_cost_microdollars == 7560 + 1400


def test_accepts_usage_record_instances():
    record = UsageRecord("m-small", 10, 5, 0)
    report = meter_usage([record, _raw("m-small", 10, 5, 0)], PRICES)
    assert report.models[0].records == 2
    assert report.models[0].cache_hit_ratio == 0.5


def test_unknown_models_are_isolated():
    records = [_raw("zeta", 500, 100, 50), _raw(), _raw("alpha", 10, 0, 10)]
    report = meter_usage(records, PRICES)
    assert report.unknown_models == ("alpha", "zeta")
    by_model = {u.model: u for u in report.models}
    assert by_model["alpha"].cost_microdollars is None
    assert by_model["zeta"].cost_microdollars is None
    assert by_model["zeta"].input_tokens == 500
    assert report.total_cost_microdollars == 7560
    assert report.input_tokens == 1710


def test_only_unknown_models_cost_zero():
    report = meter_usage([_raw("mystery")], {})
    assert report.unknown_models == ("mystery",)
    assert report.total_cost_microdollars == 0
    assert report.input_tokens == 1200


def test_empty_input():
    assert meter_usage([], PRICES) == MeterReport(
        models=(),
        unknown_models=(),
        record_count=0,
        input_tokens=0,
        cached_input_tokens=0,
        output_tokens=0,
        cache_hit_ratio=0.0,
        total_cost_microdollars=0,
    )


def test_zero_token_record():
    report = meter_usage([_raw(input_tokens=0, cached=0, output=0)], PRICES)
    assert report.models[0].cache_hit_ratio == 0.0
    assert report.models[0].cost_microdollars == 0


def test_full_cache_hit_ratio():
    report = meter_usage([_raw(input_tokens=400, cached=400, output=0)], PRICES)
    assert report.cache_hit_ratio == 1.0
    assert report.total_cost_microdollars == 120


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [(0, 0), (499_999, 0), (500_000, 1), (1_499_999, 1), (1_500_000, 2)],
)
def test_rounds_half_up_once_per_model(tokens, expected):
    prices = {"tiny": ModelPrice(input_rate=1, cached_input_rate=0, output_rate=0)}
    report = meter_usage([_raw("tiny", tokens, 0, 0)], prices)
    assert report.total_cost_microdollars == expected


def test_rounding_applies_to_model_sum_not_each_record():
    prices = {"tiny": ModelPrice(input_rate=1, cached_input_rate=0, output_rate=0)}
    records = [_raw("tiny", 250_000, 0, 0), _raw("tiny", 250_000, 0, 0)]
    assert meter_usage(records, prices).total_cost_microdollars == 1


def test_large_values_stay_exact():
    big = 10**15
    prices = {"m": ModelPrice(input_rate=1_000_001, cached_input_rate=0, output_rate=0)}
    report = meter_usage([_raw("m", big, 0, 0)], prices)
    assert report.total_cost_microdollars == big + big // 1_000_000


def test_output_order_independent_of_input_order():
    records = [_raw("m-small"), _raw("zeta"), _raw("m-large"), _raw("alpha")]
    forward = meter_usage(records, PRICES)
    backward = meter_usage(list(reversed(records)), PRICES)
    assert forward == backward
    assert [u.model for u in forward.models] == ["alpha", "m-large", "m-small", "zeta"]


def test_accepts_generator_input():
    report = meter_usage((_raw() for _ in range(3)), PRICES)
    assert report.record_count == 3
    assert report.total_cost_microdollars == 3 * 7560


def test_parse_record_round_trip():
    assert parse_record(_raw()) == UsageRecord("m-large", 1200, 200, 300)


@pytest.mark.parametrize(
    "raw",
    [
        "not a mapping",
        ["model", "m"],
        {"model": "m", "input_tokens": 1, "cached_input_tokens": 0},
        {**_raw(), "extra": 1},
        _raw(model=""),
        _raw(model="   "),
        _raw(model=None),
        _raw(input_tokens=-1, cached=0),
        _raw(output=-5),
        _raw(input_tokens=1.0, cached=0),
        _raw(input_tokens="10", cached=0),
        _raw(output=True),
        _raw(input_tokens=10, cached=11),
    ],
)
def test_malformed_records_raise(raw):
    with pytest.raises(TokenMeterError):
        meter_usage([raw], PRICES)


def test_malformed_record_error_names_missing_field():
    raw = _raw()
    del raw["output_tokens"]
    with pytest.raises(TokenMeterError, match="output_tokens"):
        parse_record(raw)


def test_usage_record_validates_directly():
    with pytest.raises(TokenMeterError):
        UsageRecord("m", 1, 2, 0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_rate": -1, "cached_input_rate": 0, "output_rate": 0},
        {"input_rate": 0, "cached_input_rate": 0.5, "output_rate": 0},
        {"input_rate": 0, "cached_input_rate": 0, "output_rate": False},
    ],
)
def test_invalid_price_raises(kwargs):
    with pytest.raises(TokenMeterError):
        ModelPrice(**kwargs)


@pytest.mark.parametrize(
    "prices",
    [
        None,
        [("m", ModelPrice(1, 1, 1))],
        {"": ModelPrice(1, 1, 1)},
        {1: ModelPrice(1, 1, 1)},
        {"m": (1, 1, 1)},
    ],
)
def test_invalid_price_table_raises(prices):
    with pytest.raises(TokenMeterError):
        meter_usage([], prices)


def test_cache_hit_ratio_helper():
    assert cache_hit_ratio(0, 0) == 0.0
    assert cache_hit_ratio(1, 4) == 0.25
    assert cache_hit_ratio(4, 4) == 1.0
    with pytest.raises(TokenMeterError):
        cache_hit_ratio(5, 4)
    with pytest.raises(TokenMeterError):
        cache_hit_ratio(-1, 4)
