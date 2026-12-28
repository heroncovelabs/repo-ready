from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal

import pytest

from repo_ready.d28a_budget_ledger_125 import (
    MICROS_PER_USD,
    DailyTotal,
    LedgerError,
    SpendRecord,
    TaskTotal,
    build_ledger,
    format_micros,
    parse_record,
    parse_usd_micros,
)


def _rec(task_id: str, day: str, amount: object) -> dict[str, object]:
    return {"task_id": task_id, "day": day, "amount_usd": amount}


# --- parse_usd_micros -------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, 0),
        (3, 3 * MICROS_PER_USD),
        ("0", 0),
        ("1.5", 1_500_000),
        ("0.000001", 1),
        ("12.345678", 12_345_678),
        ("  2.25 ", 2_250_000),
        (Decimal("0.10"), 100_000),
        (Decimal("1E+2"), 100 * MICROS_PER_USD),
        (Decimal("-0"), 0),
    ],
)
def test_parse_usd_micros_valid(value: object, expected: int) -> None:
    assert parse_usd_micros(value) == expected


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (0.1, "not float"),
        (True, "not bool"),
        (None, "not NoneType"),
        ([1], "not list"),
        (-1, "must not be negative"),
        (Decimal("-0.01"), "must not be negative"),
        (Decimal("NaN"), "must be finite"),
        (Decimal("Infinity"), "must be finite"),
        (Decimal("0.0000001"), "at most 6 decimal places"),
        ("0.0000001", "at most 6 decimal places"),
        ("-1", "non-negative decimal"),
        ("", "non-negative decimal"),
        ("1e3", "non-negative decimal"),
        ("1.", "non-negative decimal"),
        ("$5", "non-negative decimal"),
        ("1,000", "non-negative decimal"),
    ],
)
def test_parse_usd_micros_invalid(value: object, message: str) -> None:
    with pytest.raises(LedgerError, match=message):
        parse_usd_micros(value)


def test_parse_usd_micros_names_field_in_error() -> None:
    with pytest.raises(LedgerError, match="^task_cap_usd must not be negative"):
        parse_usd_micros(-5, field="task_cap_usd")


def test_ledger_error_is_value_error() -> None:
    assert issubclass(LedgerError, ValueError)


# --- format_micros ----------------------------------------------------------


@pytest.mark.parametrize(
    ("micros", "expected"),
    [
        (0, "0.000000"),
        (1, "0.000001"),
        (1_500_000, "1.500000"),
        (12_345_678, "12.345678"),
        (-250_000, "-0.250000"),
    ],
)
def test_format_micros(micros: int, expected: str) -> None:
    assert format_micros(micros) == expected


@pytest.mark.parametrize("value", [1.0, True, "1", None])
def test_format_micros_rejects_non_int(value: object) -> None:
    with pytest.raises(LedgerError, match="micros must be an int"):
        format_micros(value)  # type: ignore[arg-type]


# --- parse_record -----------------------------------------------------------


def test_parse_record_from_mapping() -> None:
    record = parse_record(_rec("t1", "2026-01-31", "0.25"))
    assert record == SpendRecord(task_id="t1", day="2026-01-31", amount_micros=250_000)


def test_parse_record_accepts_date_object() -> None:
    record = parse_record(_rec("t1", date(2024, 2, 29), 1))  # type: ignore[arg-type]
    assert record.day == "2024-02-29"


def test_parse_record_revalidates_spend_record() -> None:
    record = SpendRecord(task_id="t1", day="2026-03-01", amount_micros=7)
    assert parse_record(record) == record


@pytest.mark.parametrize("amount", [-1, 1.5, True, "5"])
def test_parse_record_rejects_bad_spend_record_amount(amount: object) -> None:
    record = SpendRecord(task_id="t1", day="2026-03-01", amount_micros=amount)  # type: ignore[arg-type]
    with pytest.raises(LedgerError, match="amount_micros must be a non-negative int"):
        parse_record(record)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("t1", "record must be a mapping or SpendRecord, not str"),
        (None, "record must be a mapping or SpendRecord, not NoneType"),
        ({"task_id": "t1", "day": "2026-01-01"}, "missing keys: amount_usd"),
        ({}, "missing keys: amount_usd, day, task_id"),
        (
            {**_rec("t1", "2026-01-01", 1), "note": "x", "cost": 2},
            "unknown keys: cost, note",
        ),
        (_rec("", "2026-01-01", 1), "task_id must not be empty"),
        (_rec("   ", "2026-01-01", 1), "task_id must not be empty"),
        (_rec(" t1", "2026-01-01", 1), "surrounding whitespace"),
        (_rec(7, "2026-01-01", 1), "task_id must be a string, not int"),  # type: ignore[arg-type]
        (_rec("t1", "2026-1-01", 1), "day must be formatted YYYY-MM-DD"),
        (_rec("t1", "20260101", 1), "day must be formatted YYYY-MM-DD"),
        (_rec("t1", "2026-01-01T00:00", 1), "day must be formatted YYYY-MM-DD"),
        (_rec("t1", "2026-02-30", 1), "not a valid calendar date"),
        (_rec("t1", "2026-13-01", 1), "not a valid calendar date"),
        (_rec("t1", 20260101, 1), "day must be an ISO date string or date, not int"),  # type: ignore[arg-type]
        (_rec("t1", datetime(2026, 1, 1), 1), "day must be a date, not a datetime"),  # type: ignore[arg-type]
        (_rec("t1", "2026-01-01", 0.5), "amount_usd must be an int"),
        (_rec("t1", "2026-01-01", "-0.5"), "amount_usd must be a non-negative"),
    ],
)
def test_parse_record_invalid(raw: object, message: str) -> None:
    with pytest.raises(LedgerError, match=message):
        parse_record(raw)  # type: ignore[arg-type]


# --- build_ledger -----------------------------------------------------------


def test_build_ledger_empty() -> None:
    summary = build_ledger([])
    assert summary.total_micros == 0
    assert summary.record_count == 0
    assert summary.tasks == ()
    assert summary.days == ()
    assert summary.task_cap_micros is None
    assert summary.daily_cap_micros is None
    assert summary.breached_tasks == ()
    assert summary.breached_days == ()
    assert summary.any_breach is False


def test_build_ledger_empty_with_caps_has_no_breach() -> None:
    summary = build_ledger([], task_cap_usd="1", daily_cap_usd=0)
    assert summary.task_cap_micros == MICROS_PER_USD
    assert summary.daily_cap_micros == 0
    assert summary.any_breach is False


def test_build_ledger_happy_path_sorted_rollups() -> None:
    records = [
        _rec("task-b", "2026-01-02", "0.50"),
        _rec("task-a", "2026-01-02", "1.25"),
        _rec("task-a", "2026-01-01", 2),
        SpendRecord(task_id="task-c", day="2026-01-01", amount_micros=10),
    ]
    summary = build_ledger(records)

    assert summary.total_micros == 3_750_010
    assert summary.record_count == 4
    assert summary.tasks == (
        TaskTotal("task-a", 3_250_000, 2, False),
        TaskTotal("task-b", 500_000, 1, False),
        TaskTotal("task-c", 10, 1, False),
    )
    assert summary.days == (
        DailyTotal("2026-01-01", 2_000_010, 2, False),
        DailyTotal("2026-01-02", 1_750_000, 2, False),
    )


def test_build_ledger_sums_are_exact() -> None:
    records = [_rec("t", "2026-01-01", "0.1") for _ in range(10)]
    records += [_rec("t", "2026-01-01", "0.2")]
    summary = build_ledger(records)
    assert summary.total_micros == 1_200_000
    assert format_micros(summary.total_micros) == "1.200000"


def test_build_ledger_handles_large_amounts_exactly() -> None:
    big = "999999999999.999999"
    summary = build_ledger([_rec("t", "2026-01-01", big)] * 3)
    assert summary.total_micros == 3 * 999_999_999_999_999_999
    assert format_micros(summary.total_micros) == "2999999999999.999997"


def test_build_ledger_order_is_independent_of_input_order() -> None:
    records = [
        _rec("z", "2026-03-03", "1"),
        _rec("a", "2026-03-01", "2"),
        _rec("m", "2026-03-02", "3"),
        _rec("a", "2026-03-03", "4"),
    ]
    forward = build_ledger(records, task_cap_usd="5", daily_cap_usd="4")
    backward = build_ledger(list(reversed(records)), task_cap_usd="5", daily_cap_usd="4")
    assert forward == backward
    assert [t.task_id for t in forward.tasks] == ["a", "m", "z"]
    assert [d.day for d in forward.days] == ["2026-03-01", "2026-03-02", "2026-03-03"]


def test_build_ledger_accepts_generator_and_does_not_mutate_input() -> None:
    records = [_rec("t1", "2026-01-01", "1.5")]
    snapshot = [dict(r) for r in records]
    summary = build_ledger(r for r in records)
    assert summary.total_micros == 1_500_000
    assert records == snapshot


def test_task_cap_boundary_is_inclusive() -> None:
    records = [
        _rec("at-cap", "2026-01-01", "1.000000"),
        _rec("over", "2026-01-01", "1.000001"),
        _rec("under", "2026-01-01", "0.999999"),
    ]
    summary = build_ledger(records, task_cap_usd="1")
    flags = {task.task_id: task.breached for task in summary.tasks}
    assert flags == {"at-cap": False, "over": True, "under": False}
    assert summary.breached_tasks == ("over",)
    assert summary.breached_days == ()
    assert summary.any_breach is True


def test_daily_cap_breach_aggregates_across_tasks() -> None:
    records = [
        _rec("t1", "2026-01-01", "0.60"),
        _rec("t2", "2026-01-01", "0.40"),
        _rec("t1", "2026-01-02", "0.60"),
        _rec("t2", "2026-01-02", "0.400001"),
    ]
    summary = build_ledger(records, daily_cap_usd=Decimal("1"))
    assert summary.breached_days == ("2026-01-02",)
    assert summary.breached_tasks == ()
    assert summary.days[0].breached is False
    assert summary.days[1].total_micros == 1_000_001


def test_zero_cap_flags_any_positive_spend() -> None:
    records = [_rec("free", "2026-01-01", "0"), _rec("paid", "2026-01-01", "0.000001")]
    summary = build_ledger(records, task_cap_usd=0)
    assert summary.breached_tasks == ("paid",)


def test_build_ledger_error_reports_record_index() -> None:
    records = [_rec("t1", "2026-01-01", "1"), _rec("t1", "2026-01-01", 1.0)]
    with pytest.raises(LedgerError, match=r"^record 1: amount_usd must be an int"):
        build_ledger(records)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"task_cap_usd": -1}, "task_cap_usd must not be negative"),
        ({"task_cap_usd": 1.5}, "task_cap_usd must be an int"),
        ({"daily_cap_usd": "abc"}, "daily_cap_usd must be a non-negative decimal"),
        ({"daily_cap_usd": Decimal("NaN")}, "daily_cap_usd must be finite"),
    ],
)
def test_build_ledger_rejects_invalid_caps(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(LedgerError, match=message):
        build_ledger([], **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("records", ["abc", b"abc", _rec("t1", "2026-01-01", 1)])
def test_build_ledger_rejects_single_value_instead_of_iterable(records: object) -> None:
    with pytest.raises(LedgerError, match="records must be an iterable of records"):
        build_ledger(records)  # type: ignore[arg-type]


def test_summary_dataclasses_are_frozen() -> None:
    summary = build_ledger([_rec("t1", "2026-01-01", 1)])
    with pytest.raises(AttributeError):
        summary.total_micros = 0  # type: ignore[misc]
    with pytest.raises(AttributeError):
        summary.tasks[0].breached = True  # type: ignore[misc]
