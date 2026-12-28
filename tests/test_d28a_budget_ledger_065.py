from datetime import date, datetime
from decimal import Decimal

import pytest

from repo_ready.d28a_budget_ledger_065 import (
    MICROS_PER_USD,
    DailyTotal,
    LedgerSummary,
    SpendRecord,
    TaskTotal,
    format_micros,
    parse_record,
    summarize_spend,
    usd_to_micros,
)

D1 = date(2026, 1, 30)
D2 = date(2026, 1, 31)


def _record(task_id: str, day: date, micros: int) -> SpendRecord:
    return SpendRecord(task_id=task_id, day=day, amount_micros=micros)


# usd_to_micros -------------------------------------------------------------


@pytest.mark.parametrize(
    ("amount", "expected"),
    [
        ("0", 0),
        ("0.000001", 1),
        ("0.1", 100_000),
        (" 1.25 ", 1_250_000),
        ("1.250000000", 1_250_000),
        (Decimal("12.345678"), 12_345_678),
        (3, 3 * MICROS_PER_USD),
        ("1e2", 100 * MICROS_PER_USD),
    ],
)
def test_usd_to_micros_exact(amount, expected):
    assert usd_to_micros(amount) == expected


def test_usd_to_micros_sums_exactly_where_floats_drift():
    assert usd_to_micros("0.1") + usd_to_micros("0.2") == usd_to_micros("0.3")


@pytest.mark.parametrize("amount", [0.1, True, None, [1]])
def test_usd_to_micros_rejects_wrong_types(amount):
    with pytest.raises(TypeError, match="amount must be a Decimal, int or str"):
        usd_to_micros(amount)


@pytest.mark.parametrize(
    ("amount", "message"),
    [
        ("abc", "not a valid decimal"),
        ("", "not a valid decimal"),
        ("NaN", "must be finite"),
        ("Infinity", "must be finite"),
        ("-0.01", "must be non-negative"),
        (-1, "must be non-negative"),
        ("0.0000001", "sub-microdollar precision"),
    ],
)
def test_usd_to_micros_rejects_bad_values(amount, message):
    with pytest.raises(ValueError, match=message):
        usd_to_micros(amount)


# format_micros -------------------------------------------------------------


@pytest.mark.parametrize(
    ("micros", "expected"),
    [(0, "0.000000"), (1, "0.000001"), (1_250_000, "1.250000"), (123_000_000_007, "123000.000007")],
)
def test_format_micros(micros, expected):
    assert format_micros(micros) == expected


def test_format_micros_rejects_invalid():
    with pytest.raises(ValueError, match="non-negative"):
        format_micros(-1)
    with pytest.raises(TypeError, match="must be an int"):
        format_micros(1.0)


# SpendRecord ---------------------------------------------------------------


def test_spend_record_validates_fields():
    with pytest.raises(TypeError, match="task_id must be a str"):
        SpendRecord(task_id=1, day=D1, amount_micros=1)
    with pytest.raises(ValueError, match="task_id must be a non-empty"):
        SpendRecord(task_id="  ", day=D1, amount_micros=1)
    with pytest.raises(TypeError, match="day must be a datetime.date"):
        SpendRecord(task_id="a", day="2026-01-30", amount_micros=1)
    with pytest.raises(TypeError, match="day must be a datetime.date"):
        SpendRecord(task_id="a", day=datetime(2026, 1, 30), amount_micros=1)
    with pytest.raises(TypeError, match="amount_micros must be an int"):
        SpendRecord(task_id="a", day=D1, amount_micros=True)
    with pytest.raises(ValueError, match="amount_micros must be non-negative"):
        SpendRecord(task_id="a", day=D1, amount_micros=-5)


# parse_record --------------------------------------------------------------


def test_parse_record_happy_path():
    record = parse_record({"task_id": "job-1", "day": "2026-01-31", "amount_usd": "0.125"})
    assert record == SpendRecord(task_id="job-1", day=D2, amount_micros=125_000)


def test_parse_record_accepts_date_objects():
    record = parse_record({"task_id": "job-1", "day": D1, "amount_usd": Decimal("2")})
    assert record.day == D1
    assert record.amount_micros == 2 * MICROS_PER_USD


def test_parse_record_rejects_non_mapping():
    with pytest.raises(TypeError, match="record must be a mapping"):
        parse_record([("task_id", "a")])


def test_parse_record_reports_missing_keys_sorted():
    with pytest.raises(ValueError, match="missing keys: amount_usd, day"):
        parse_record({"task_id": "a"})


def test_parse_record_rejects_unexpected_keys():
    with pytest.raises(ValueError, match="unexpected keys: note"):
        parse_record({"task_id": "a", "day": "2026-01-30", "amount_usd": "1", "note": "x"})


@pytest.mark.parametrize(
    ("day", "error", "message"),
    [
        ("2026-02-30", ValueError, "not an ISO date"),
        ("yesterday", ValueError, "not an ISO date"),
        (20260130, TypeError, "ISO date string, got int"),
        (datetime(2026, 1, 30, 12), TypeError, "not a datetime"),
    ],
)
def test_parse_record_rejects_bad_days(day, error, message):
    with pytest.raises(error, match=message):
        parse_record({"task_id": "a", "day": day, "amount_usd": "1"})


def test_parse_record_rejects_bad_task_id_and_amount():
    with pytest.raises(ValueError, match="task_id must be a non-empty"):
        parse_record({"task_id": "", "day": "2026-01-30", "amount_usd": "1"})
    with pytest.raises(TypeError, match="amount must be a Decimal, int or str"):
        parse_record({"task_id": "a", "day": "2026-01-30", "amount_usd": 1.5})


# summarize_spend -----------------------------------------------------------


def test_summarize_empty_input():
    summary = summarize_spend([], task_cap_micros=0, daily_cap_micros=0)
    assert summary == LedgerSummary(tasks=(), days=(), total_micros=0, record_count=0)
    assert summary.breached_task_ids == ()
    assert summary.breached_days == ()


def test_summarize_rolls_up_tasks_and_days():
    records = [
        _record("b", D2, 300),
        _record("a", D1, 100),
        _record("a", D2, 200),
        _record("b", D1, 400),
        _record("a", D1, 5),
    ]
    summary = summarize_spend(records)
    assert summary.tasks == (
        TaskTotal(task_id="a", total_micros=305, record_count=3, cap_breached=False),
        TaskTotal(task_id="b", total_micros=700, record_count=2, cap_breached=False),
    )
    assert summary.days == (
        DailyTotal(day=D1, total_micros=505, record_count=3, cap_breached=False),
        DailyTotal(day=D2, total_micros=500, record_count=2, cap_breached=False),
    )
    assert summary.total_micros == 1005
    assert summary.record_count == 5


def test_summarize_is_order_independent_and_accepts_generators():
    records = [_record("z", D2, 1), _record("m", D1, 2), _record("a", D2, 3)]
    forward = summarize_spend(records, task_cap_micros=1, daily_cap_micros=2)
    backward = summarize_spend(reversed(records), task_cap_micros=1, daily_cap_micros=2)
    generated = summarize_spend((r for r in records), task_cap_micros=1, daily_cap_micros=2)
    assert forward == backward == generated
    assert [task.task_id for task in forward.tasks] == ["a", "m", "z"]
    assert [daily.day for daily in forward.days] == [D1, D2]


def test_cap_equal_to_total_is_not_a_breach():
    records = [_record("a", D1, 500), _record("a", D1, 500), _record("b", D2, 1001)]
    summary = summarize_spend(records, task_cap_micros=1000, daily_cap_micros=1000)
    assert [task.cap_breached for task in summary.tasks] == [False, True]
    assert [daily.cap_breached for daily in summary.days] == [False, True]
    assert summary.breached_task_ids == ("b",)
    assert summary.breached_days == (D2,)


def test_zero_cap_breaches_any_positive_spend_only():
    records = [_record("free", D1, 0), _record("paid", D1, 1)]
    summary = summarize_spend(records, task_cap_micros=0)
    assert summary.breached_task_ids == ("paid",)
    assert summary.breached_days == ()


def test_daily_cap_spans_tasks():
    records = [_record("a", D1, 600), _record("b", D1, 600)]
    summary = summarize_spend(records, task_cap_micros=1000, daily_cap_micros=1000)
    assert summary.breached_task_ids == ()
    assert summary.breached_days == (D1,)


def test_large_values_stay_exact():
    big = 10**15 * MICROS_PER_USD + 1
    summary = summarize_spend([_record("a", D1, big), _record("a", D1, big)])
    assert summary.total_micros == 2 * big
    assert format_micros(summary.total_micros) == "2000000000000000.000002"


def test_summarize_with_parsed_records():
    raw = [
        {"task_id": "job-2", "day": "2026-01-31", "amount_usd": "0.10"},
        {"task_id": "job-1", "day": "2026-01-30", "amount_usd": "0.20"},
        {"task_id": "job-2", "day": "2026-01-30", "amount_usd": "0.000001"},
    ]
    summary = summarize_spend(
        (parse_record(item) for item in raw),
        task_cap_micros=usd_to_micros("0.1"),
    )
    assert format_micros(summary.total_micros) == "0.300001"
    assert summary.breached_task_ids == ("job-1", "job-2")


def test_summarize_rejects_non_records():
    with pytest.raises(TypeError, match=r"records\[1\] must be a SpendRecord, got dict"):
        summarize_spend([_record("a", D1, 1), {"task_id": "a"}])


@pytest.mark.parametrize("cap_name", ["task_cap_micros", "daily_cap_micros"])
def test_summarize_rejects_invalid_caps(cap_name):
    with pytest.raises(ValueError, match=f"{cap_name} must be non-negative"):
        summarize_spend([], **{cap_name: -1})
    with pytest.raises(TypeError, match=f"{cap_name} must be an int"):
        summarize_spend([], **{cap_name: 1.5})
    with pytest.raises(TypeError, match=f"{cap_name} must be an int"):
        summarize_spend([], **{cap_name: False})
