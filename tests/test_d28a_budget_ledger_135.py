from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal

import pytest

from repo_ready.d28a_budget_ledger_135 import (
    MICROS_PER_USD,
    DailyTotal,
    SpendRecord,
    TaskTotal,
    build_ledger,
    format_micros,
    parse_record,
    parse_usd_micros,
)

D1 = date(2026, 1, 1)
D2 = date(2026, 1, 2)


def rec(task_id: str, day: date, micros: int) -> SpendRecord:
    return SpendRecord(task_id=task_id, day=day, amount_micros=micros)


# parse_usd_micros


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("0", 0),
        ("0.000001", 1),
        ("1", MICROS_PER_USD),
        ("12.345678", 12_345_678),
        ("  2.50 ", 2_500_000),
        ("1e2", 100 * MICROS_PER_USD),
        ("-0", 0),
        (Decimal("0.10"), 100_000),
        (3, 3 * MICROS_PER_USD),
        ("1.500000000", 1_500_000),
    ],
)
def test_parse_usd_micros_valid(value: object, expected: int) -> None:
    assert parse_usd_micros(value) == expected


def test_parse_usd_micros_is_exact_beyond_default_decimal_precision() -> None:
    value = "1234567890123456789012345678.123456"
    assert parse_usd_micros(value) == 1234567890123456789012345678123456


def test_parse_usd_micros_rejects_sub_micro_precision() -> None:
    with pytest.raises(ValueError, match="finer than one microdollar"):
        parse_usd_micros("0.0000001")


@pytest.mark.parametrize("value", ["-0.01", -1])
def test_parse_usd_micros_rejects_negative(value: object) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        parse_usd_micros(value)


@pytest.mark.parametrize("value", ["abc", "", "1.2.3"])
def test_parse_usd_micros_rejects_malformed(value: str) -> None:
    with pytest.raises(ValueError, match="not a valid decimal"):
        parse_usd_micros(value)


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_parse_usd_micros_rejects_non_finite(value: str) -> None:
    with pytest.raises(ValueError, match="finite"):
        parse_usd_micros(value)


@pytest.mark.parametrize("value", [1.5, True, None, [1]])
def test_parse_usd_micros_rejects_wrong_types(value: object) -> None:
    with pytest.raises(TypeError, match="amount_usd must be"):
        parse_usd_micros(value)


# SpendRecord validation


def test_spend_record_rejects_blank_task_id() -> None:
    with pytest.raises(ValueError, match="task_id must be a non-empty"):
        rec("  ", D1, 1)


def test_spend_record_rejects_non_str_task_id() -> None:
    with pytest.raises(TypeError, match="task_id must be a str"):
        SpendRecord(task_id=7, day=D1, amount_micros=1)  # type: ignore[arg-type]


def test_spend_record_rejects_datetime_day() -> None:
    with pytest.raises(TypeError, match="day must be a datetime.date"):
        rec("t", datetime(2026, 1, 1), 1)


@pytest.mark.parametrize("micros", [1.0, True, "5"])
def test_spend_record_rejects_non_int_amount(micros: object) -> None:
    with pytest.raises(TypeError, match="amount_micros must be an int"):
        SpendRecord(task_id="t", day=D1, amount_micros=micros)  # type: ignore[arg-type]


def test_spend_record_rejects_negative_amount() -> None:
    with pytest.raises(ValueError, match="amount_micros must be non-negative"):
        rec("t", D1, -1)


# parse_record


def test_parse_record_happy_path() -> None:
    record = parse_record({"task_id": "job-1", "day": "2026-01-02", "amount_usd": "0.25"})
    assert record == SpendRecord("job-1", D2, 250_000)


def test_parse_record_accepts_date_object() -> None:
    record = parse_record({"task_id": "job-1", "day": D1, "amount_usd": 1})
    assert record.day == D1


def test_parse_record_reports_missing_keys() -> None:
    with pytest.raises(ValueError, match="missing required keys: day, amount_usd"):
        parse_record({"task_id": "job-1"})


def test_parse_record_reports_unknown_keys() -> None:
    raw = {"task_id": "a", "day": "2026-01-01", "amount_usd": "1", "note": "x"}
    with pytest.raises(ValueError, match="unknown keys: note"):
        parse_record(raw)


def test_parse_record_rejects_non_mapping() -> None:
    with pytest.raises(TypeError, match="record must be a mapping"):
        parse_record([("task_id", "a")])  # type: ignore[arg-type]


@pytest.mark.parametrize("day", ["2026-13-01", "01/02/2026", "yesterday"])
def test_parse_record_rejects_malformed_day(day: str) -> None:
    with pytest.raises(ValueError, match="day is not an ISO date"):
        parse_record({"task_id": "a", "day": day, "amount_usd": "1"})


@pytest.mark.parametrize("day", [20260101, None, datetime(2026, 1, 1)])
def test_parse_record_rejects_wrong_day_type(day: object) -> None:
    with pytest.raises(TypeError, match="day must be a datetime.date or ISO date string"):
        parse_record({"task_id": "a", "day": day, "amount_usd": "1"})


def test_parse_record_rejects_float_amount() -> None:
    with pytest.raises(TypeError, match="amount_usd must be"):
        parse_record({"task_id": "a", "day": "2026-01-01", "amount_usd": 0.1})


# build_ledger


def test_build_ledger_empty() -> None:
    summary = build_ledger([])
    assert summary.total_micros == 0
    assert summary.record_count == 0
    assert summary.tasks == ()
    assert summary.days == ()
    assert summary.any_breach is False


def test_build_ledger_aggregates_and_sorts() -> None:
    records = [
        rec("zeta", D2, 300_000),
        rec("alpha", D2, 100_001),
        rec("zeta", D1, 1),
        rec("alpha", D1, 999_999),
    ]
    summary = build_ledger(records)
    assert summary.total_micros == 1_400_001
    assert summary.record_count == 4
    assert summary.tasks == (
        TaskTotal("alpha", 1_100_000, 2, False),
        TaskTotal("zeta", 300_001, 2, False),
    )
    assert summary.days == (
        DailyTotal(D1, 1_000_000, 2, False),
        DailyTotal(D2, 400_001, 2, False),
    )


def test_build_ledger_is_order_independent() -> None:
    records = [rec("b", D2, 5), rec("a", D1, 7), rec("c", D1, 11), rec("a", D2, 13)]
    assert build_ledger(records) == build_ledger(list(reversed(records)))


def test_build_ledger_float_free_sum_is_exact() -> None:
    records = [parse_record({"task_id": "t", "day": "2026-01-01", "amount_usd": "0.1"})] * 10
    summary = build_ledger(records)
    assert summary.total_micros == MICROS_PER_USD
    assert format_micros(summary.total_micros) == "1.000000"


def test_build_ledger_accepts_generator() -> None:
    summary = build_ledger(rec("t", D1, n) for n in range(4))
    assert summary.total_micros == 6
    assert summary.record_count == 4


def test_build_ledger_cap_boundaries() -> None:
    records = [rec("at-cap", D1, 500), rec("over-cap", D2, 501), rec("under", D2, 0)]
    summary = build_ledger(records, task_cap_micros=500, daily_cap_micros=500)
    assert [(t.task_id, t.breached) for t in summary.tasks] == [
        ("at-cap", False),
        ("over-cap", True),
        ("under", False),
    ]
    assert [(d.day, d.breached) for d in summary.days] == [(D1, False), (D2, True)]
    assert summary.breached_tasks == ("over-cap",)
    assert summary.breached_days == (D2,)
    assert summary.any_breach is True
    assert summary.task_cap_micros == 500
    assert summary.daily_cap_micros == 500


def test_build_ledger_zero_cap_flags_any_spend() -> None:
    summary = build_ledger([rec("a", D1, 0), rec("b", D1, 1)], task_cap_micros=0)
    assert summary.breached_tasks == ("b",)
    assert summary.breached_days == ()


def test_build_ledger_without_caps_never_breaches() -> None:
    summary = build_ledger([rec("a", D1, 10**15)])
    assert summary.any_breach is False
    assert summary.task_cap_micros is None
    assert summary.daily_cap_micros is None


def test_build_ledger_daily_cap_only() -> None:
    summary = build_ledger([rec("a", D1, 6), rec("b", D1, 5)], daily_cap_micros=10)
    assert summary.breached_tasks == ()
    assert summary.breached_days == (D1,)


def test_build_ledger_rejects_non_record() -> None:
    with pytest.raises(TypeError, match=r"records\[1\] must be a SpendRecord, got dict"):
        build_ledger([rec("a", D1, 1), {"task_id": "b"}])  # type: ignore[list-item]


@pytest.mark.parametrize("cap_name", ["task_cap_micros", "daily_cap_micros"])
def test_build_ledger_rejects_negative_cap(cap_name: str) -> None:
    with pytest.raises(ValueError, match=f"{cap_name} must be non-negative"):
        build_ledger([], **{cap_name: -1})


@pytest.mark.parametrize("cap", [1.5, True, "10"])
def test_build_ledger_rejects_non_int_cap(cap: object) -> None:
    with pytest.raises(TypeError, match="task_cap_micros must be an int"):
        build_ledger([], task_cap_micros=cap)  # type: ignore[arg-type]


# format_micros


@pytest.mark.parametrize(
    ("micros", "expected"),
    [
        (0, "0.000000"),
        (1, "0.000001"),
        (1_000_000, "1.000000"),
        (12_345_678, "12.345678"),
        (-1_500_000, "-1.500000"),
    ],
)
def test_format_micros(micros: int, expected: str) -> None:
    assert format_micros(micros) == expected


@pytest.mark.parametrize("micros", [1.0, False, "1"])
def test_format_micros_rejects_non_int(micros: object) -> None:
    with pytest.raises(TypeError, match="micros must be an int"):
        format_micros(micros)  # type: ignore[arg-type]
