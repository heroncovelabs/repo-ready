from datetime import date, datetime
from decimal import Decimal

import pytest

from repo_ready.d28a_budget_ledger_165 import (
    MICROS_PER_USD,
    DailyTotal,
    LedgerSummary,
    SpendRecord,
    TaskTotal,
    parse_record,
    summarize_ledger,
    usd_to_micros,
)

D1 = date(2026, 1, 1)
D2 = date(2026, 1, 2)


def _raw(task_id="t1", day="2026-01-01", amount_usd="1.00"):
    return {"task_id": task_id, "day": day, "amount_usd": amount_usd}


# usd_to_micros


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("0", 0),
        (0, 0),
        ("0.000001", 1),
        ("1", MICROS_PER_USD),
        (3, 3 * MICROS_PER_USD),
        (Decimal("12.345678"), 12_345_678),
        ("  2.50 ", 2_500_000),
        ("1.500000000", 1_500_000),
        ("1E+2", 100 * MICROS_PER_USD),
        ("-0", 0),
    ],
)
def test_usd_to_micros_valid(value, expected):
    assert usd_to_micros(value) == expected


def test_usd_to_micros_is_exact_for_large_sums():
    assert usd_to_micros("123456789012.345678") == 123_456_789_012_345_678


@pytest.mark.parametrize("value", [1.5, True, None, [1], b"1"])
def test_usd_to_micros_rejects_wrong_types(value):
    with pytest.raises(TypeError, match="amount_usd must be a Decimal, int or str"):
        usd_to_micros(value)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("abc", "not a valid decimal"),
        ("", "not a valid decimal"),
        ("NaN", "must be finite"),
        ("Infinity", "must be finite"),
        ("-0.01", "must not be negative"),
        (-1, "must not be negative"),
        ("0.0000001", "more than 6 decimal places"),
    ],
)
def test_usd_to_micros_rejects_bad_values(value, message):
    with pytest.raises(ValueError, match=message):
        usd_to_micros(value)


def test_usd_to_micros_uses_given_name_in_errors():
    with pytest.raises(ValueError, match="^daily_cap must not be negative"):
        usd_to_micros("-1", name="daily_cap")


# SpendRecord / parse_record


def test_parse_record_happy_path():
    assert parse_record(_raw(amount_usd="0.25")) == SpendRecord("t1", D1, 250_000)


def test_parse_record_accepts_date_instance():
    assert parse_record(_raw(day=D2)).day == D2


def test_parse_record_rejects_non_mapping():
    with pytest.raises(TypeError, match="record must be a mapping, got list"):
        parse_record(["t1", "2026-01-01", "1"])


def test_parse_record_reports_missing_keys_sorted():
    with pytest.raises(ValueError, match="missing keys: amount_usd, day"):
        parse_record({"task_id": "t1"})


def test_parse_record_rejects_unknown_keys():
    with pytest.raises(ValueError, match="unknown keys: note"):
        parse_record({**_raw(), "note": "x"})


@pytest.mark.parametrize("task_id", ["", "   "])
def test_parse_record_rejects_blank_task_id(task_id):
    with pytest.raises(ValueError, match="task_id must be a non-empty string"):
        parse_record(_raw(task_id=task_id))


def test_parse_record_rejects_non_string_task_id():
    with pytest.raises(TypeError, match="task_id must be a str, got int"):
        parse_record(_raw(task_id=7))


@pytest.mark.parametrize("day", ["2026-13-01", "2026-02-30", "20260101", "yesterday", "2026-01-01T00:00"])
def test_parse_record_rejects_malformed_day(day):
    with pytest.raises(ValueError, match="day must be an ISO YYYY-MM-DD date"):
        parse_record(_raw(day=day))


@pytest.mark.parametrize("day", [datetime(2026, 1, 1, 12), 20260101, None])
def test_parse_record_rejects_wrong_day_type(day):
    with pytest.raises(TypeError, match="day must be a date or ISO date string"):
        parse_record(_raw(day=day))


def test_spend_record_validates_direct_construction():
    with pytest.raises(ValueError, match="micros must not be negative"):
        SpendRecord("t1", D1, -1)
    with pytest.raises(TypeError, match="micros must be an int, got bool"):
        SpendRecord("t1", D1, True)
    with pytest.raises(TypeError, match="day must be a date"):
        SpendRecord("t1", "2026-01-01", 1)  # type: ignore[arg-type]


# summarize_ledger


def test_summarize_empty_input():
    assert summarize_ledger([]) == LedgerSummary(total_micros=0, record_count=0, tasks=(), days=())


def test_summarize_empty_input_with_caps():
    summary = summarize_ledger(iter(()), task_caps={"t1": "1"}, daily_cap="5")
    assert summary.tasks == () and summary.days == ()
    assert summary.breached_task_ids == () and summary.breached_days == ()


def test_summarize_happy_path_sorted_rollups():
    records = [
        _raw("beta", "2026-01-02", "0.10"),
        _raw("alpha", "2026-01-02", "0.20"),
        SpendRecord("beta", D1, 300_000),
        _raw("alpha", "2026-01-01", Decimal("0.000001")),
    ]
    summary = summarize_ledger(records)
    assert summary.total_micros == 600_001
    assert summary.record_count == 4
    assert summary.tasks == (
        TaskTotal("alpha", 200_001, 2, None, False),
        TaskTotal("beta", 400_000, 2, None, False),
    )
    assert summary.days == (
        DailyTotal(D1, 300_001, 2, False),
        DailyTotal(D2, 300_000, 2, False),
    )


def test_summarize_avoids_float_rounding_error():
    summary = summarize_ledger([_raw(amount_usd="0.1"), _raw(amount_usd="0.2")])
    assert summary.total_micros == 300_000


def test_summarize_output_is_independent_of_input_order():
    records = [
        _raw("c", "2026-01-03", "1"),
        _raw("a", "2026-01-01", "2"),
        _raw("b", "2026-01-02", "3"),
    ]
    caps = {"a": "1", "b": "5"}
    assert summarize_ledger(records, task_caps=caps) == summarize_ledger(
        list(reversed(records)), task_caps=caps
    )


def test_task_cap_breach_is_strictly_greater_than_cap():
    records = [
        _raw("at_cap", amount_usd="1.000000"),
        _raw("over_cap", amount_usd="1.000001"),
        _raw("under_cap", amount_usd="0.999999"),
        _raw("no_cap", amount_usd="1000"),
    ]
    caps = {"at_cap": "1", "over_cap": "1", "under_cap": "1", "unused": "9"}
    summary = summarize_ledger(records, task_caps=caps)
    flags = {task.task_id: (task.cap_micros, task.breached) for task in summary.tasks}
    assert flags == {
        "at_cap": (MICROS_PER_USD, False),
        "no_cap": (None, False),
        "over_cap": (MICROS_PER_USD, True),
        "under_cap": (MICROS_PER_USD, False),
    }
    assert summary.breached_task_ids == ("over_cap",)


def test_zero_cap_breaches_on_any_spend():
    summary = summarize_ledger(
        [_raw("free", amount_usd="0"), _raw("paid", amount_usd="0.000001")],
        task_caps={"free": 0, "paid": 0},
    )
    assert summary.breached_task_ids == ("paid",)


def test_daily_cap_breach_flags():
    records = [
        _raw("a", "2026-01-01", "2"),
        _raw("b", "2026-01-01", "1.5"),
        _raw("a", "2026-01-02", "3"),
    ]
    summary = summarize_ledger(records, daily_cap="3")
    assert [(d.day, d.micros, d.breached) for d in summary.days] == [
        (D1, 3_500_000, True),
        (D2, 3_000_000, False),
    ]
    assert summary.breached_days == (D1,)


def test_summarize_does_not_mutate_inputs():
    records = [_raw()]
    caps = {"t1": "0.5"}
    snapshot = ([dict(r) for r in records], dict(caps))
    summarize_ledger(records, task_caps=caps, daily_cap="1")
    assert (records, caps) == snapshot


def test_summarize_reports_index_of_malformed_record():
    with pytest.raises(ValueError, match=r"^record 1: amount_usd must not be negative"):
        summarize_ledger([_raw(), _raw(amount_usd="-1")])
    with pytest.raises(TypeError, match=r"^record 0: record must be a mapping, got int"):
        summarize_ledger([42])


@pytest.mark.parametrize("records", ["abc", {"task_id": "t1"}, 5, None])
def test_summarize_rejects_non_iterable_records(records):
    with pytest.raises(TypeError, match="records must be an iterable of records"):
        summarize_ledger(records)


def test_summarize_rejects_bad_task_caps():
    with pytest.raises(TypeError, match="task_caps must be a mapping"):
        summarize_ledger([], task_caps=[("t1", "1")])
    with pytest.raises(ValueError, match="cap for task 't1' must not be negative"):
        summarize_ledger([], task_caps={"t1": "-1"})
    with pytest.raises(TypeError, match="cap for task 't1' must be a Decimal, int or str, got float"):
        summarize_ledger([], task_caps={"t1": 1.0})
    with pytest.raises(ValueError, match="task_id must be a non-empty string"):
        summarize_ledger([], task_caps={"": "1"})


def test_summarize_rejects_bad_daily_cap():
    with pytest.raises(ValueError, match="daily_cap has more than 6 decimal places"):
        summarize_ledger([], daily_cap="0.0000001")
    with pytest.raises(TypeError, match="daily_cap must be a Decimal, int or str, got float"):
        summarize_ledger([], daily_cap=2.0)
