import dataclasses
from datetime import date, datetime
from decimal import Decimal

import pytest

from repo_ready.d28a_budget_ledger_115 import (
    DailyTotal,
    LedgerSummary,
    SpendRecord,
    TaskTotal,
    format_micros,
    parse_spend_record,
    summarize_ledger,
    usd_to_micros,
)


def rec(task_id="t1", day="2026-12-01", amount="1.00"):
    return {"task_id": task_id, "day": day, "amount_usd": amount}


# usd_to_micros


@pytest.mark.parametrize(
    ("amount", "expected"),
    [
        (0, 0),
        (3, 3_000_000),
        ("0", 0),
        ("0.000001", 1),
        ("12.34", 12_340_000),
        ("0.999999", 999_999),
        (Decimal("1.5"), 1_500_000),
        (Decimal("1E+2"), 100_000_000),
        (Decimal("2.500000000"), 2_500_000),
    ],
)
def test_usd_to_micros_exact(amount, expected):
    assert usd_to_micros(amount) == expected


def test_usd_to_micros_sums_are_exact_where_floats_drift():
    assert 0.1 + 0.2 != 0.3
    assert usd_to_micros("0.1") + usd_to_micros("0.2") == usd_to_micros("0.3")


@pytest.mark.parametrize("amount", [1.5, True, None, [1], b"1"])
def test_usd_to_micros_rejects_wrong_types(amount):
    with pytest.raises(TypeError, match="amount_usd must be an int, Decimal or decimal string"):
        usd_to_micros(amount)


@pytest.mark.parametrize("amount", ["", "abc", "1,00", " 1", "1.", ".5", "1e3", "NaN", "+1", "٣"])
def test_usd_to_micros_rejects_malformed_strings(amount):
    with pytest.raises(ValueError, match="not a plain decimal number"):
        usd_to_micros(amount)


@pytest.mark.parametrize("amount", ["-0.01", -1, Decimal("-1")])
def test_usd_to_micros_rejects_negative(amount):
    with pytest.raises(ValueError, match="must be non-negative"):
        usd_to_micros(amount)


@pytest.mark.parametrize("amount", ["0.0000001", Decimal("1.1234567")])
def test_usd_to_micros_rejects_sub_micro_precision(amount):
    with pytest.raises(ValueError, match="more than 6 decimal places"):
        usd_to_micros(amount)


@pytest.mark.parametrize("amount", [Decimal("NaN"), Decimal("Infinity")])
def test_usd_to_micros_rejects_non_finite_decimals(amount):
    with pytest.raises(ValueError, match="must be finite"):
        usd_to_micros(amount)


def test_usd_to_micros_uses_field_name_in_errors():
    with pytest.raises(ValueError, match="^daily_cap_usd must be non-negative"):
        usd_to_micros(-1, field="daily_cap_usd")


# format_micros


@pytest.mark.parametrize(
    ("micros", "expected"),
    [(0, "$0.000000"), (1, "$0.000001"), (12_340_000, "$12.340000"), (-1_500_000, "-$1.500000")],
)
def test_format_micros(micros, expected):
    assert format_micros(micros) == expected


@pytest.mark.parametrize("micros", [1.0, True, "1"])
def test_format_micros_rejects_non_int(micros):
    with pytest.raises(TypeError, match="micros must be an int"):
        format_micros(micros)


# parse_spend_record


def test_parse_spend_record_happy_path():
    assert parse_spend_record(rec(amount="2.5")) == SpendRecord("t1", date(2026, 12, 1), 2_500_000)


def test_parse_spend_record_accepts_date_object():
    record = parse_spend_record(rec(day=date(2024, 2, 29)))
    assert record.day == date(2024, 2, 29)


def test_spend_record_is_frozen():
    record = parse_spend_record(rec())
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.amount_micros = 0  # type: ignore[misc]


@pytest.mark.parametrize("raw", [None, [("task_id", "t1")], "t1"])
def test_parse_spend_record_rejects_non_mapping(raw):
    with pytest.raises(TypeError, match="record must be a mapping"):
        parse_spend_record(raw)


def test_parse_spend_record_reports_missing_keys_sorted():
    with pytest.raises(ValueError, match="missing keys: amount_usd, day"):
        parse_spend_record({"task_id": "t1"})


def test_parse_spend_record_rejects_unexpected_keys():
    raw = rec()
    raw["note"] = "x"
    with pytest.raises(ValueError, match="unexpected keys: note"):
        parse_spend_record(raw)


def test_parse_spend_record_rejects_non_string_task_id():
    with pytest.raises(TypeError, match="task_id must be a str, got int"):
        parse_spend_record(rec(task_id=7))


@pytest.mark.parametrize("task_id", ["", "   "])
def test_parse_spend_record_rejects_blank_task_id(task_id):
    with pytest.raises(ValueError, match="task_id must be a non-empty string"):
        parse_spend_record(rec(task_id=task_id))


@pytest.mark.parametrize("day", ["2026/12/01", "20261201", "2026-1-01", "2026-12-01T00:00"])
def test_parse_spend_record_rejects_bad_day_format(day):
    with pytest.raises(ValueError, match="YYYY-MM-DD format"):
        parse_spend_record(rec(day=day))


@pytest.mark.parametrize("day", ["2026-02-29", "2026-13-01", "2026-04-31"])
def test_parse_spend_record_rejects_impossible_dates(day):
    with pytest.raises(ValueError, match="not a valid calendar date"):
        parse_spend_record(rec(day=day))


def test_parse_spend_record_rejects_datetime_and_other_day_types():
    with pytest.raises(TypeError, match="not a datetime"):
        parse_spend_record(rec(day=datetime(2026, 12, 1)))
    with pytest.raises(TypeError, match="got int"):
        parse_spend_record(rec(day=20261201))


# summarize_ledger


def test_summarize_empty_ledger():
    assert summarize_ledger([]) == LedgerSummary(total_micros=0, record_count=0, tasks=(), days=())


def test_summarize_accepts_generator():
    summary = summarize_ledger(rec(amount=str(n)) for n in range(3))
    assert summary.total_micros == 3_000_000
    assert summary.record_count == 3


def test_summarize_rolls_up_per_task_and_per_day_in_sorted_order():
    records = [
        rec("beta", "2026-12-02", "0.10"),
        rec("alpha", "2026-12-01", "0.20"),
        rec("beta", "2026-12-01", "0.30"),
        rec("alpha", "2026-12-02", "0.000001"),
    ]
    summary = summarize_ledger(records)
    assert summary.total_micros == 600_001
    assert summary.record_count == 4
    assert summary.tasks == (
        TaskTotal("alpha", 200_001, 2, None, False),
        TaskTotal("beta", 400_000, 2, None, False),
    )
    assert summary.days == (
        DailyTotal(date(2026, 12, 1), 500_000, 2, None, False),
        DailyTotal(date(2026, 12, 2), 100_001, 2, None, False),
    )
    assert summary.breached_tasks == ()
    assert summary.breached_days == ()


def test_summarize_output_is_independent_of_input_order():
    records = [rec("b", "2026-12-03"), rec("a", "2026-12-01"), rec("c", "2026-12-02")]
    assert summarize_ledger(records) == summarize_ledger(list(reversed(records)))


def test_summarize_merges_string_and_date_days():
    summary = summarize_ledger([rec(day="2026-12-01"), rec(day=date(2026, 12, 1))])
    assert summary.days == (DailyTotal(date(2026, 12, 1), 2_000_000, 2, None, False),)


def test_task_cap_breach_is_strictly_greater_than_cap():
    records = [rec("at_cap", amount="5"), rec("over", amount="5.000001"), rec("uncapped", amount="999")]
    summary = summarize_ledger(records, task_caps_usd={"at_cap": "5", "over": 5, "unused": "1"})
    assert summary.tasks == (
        TaskTotal("at_cap", 5_000_000, 1, 5_000_000, False),
        TaskTotal("over", 5_000_001, 1, 5_000_000, True),
        TaskTotal("uncapped", 999_000_000, 1, None, False),
    )
    assert summary.breached_tasks == ("over",)


def test_daily_cap_breach_flags_only_days_over_cap():
    records = [
        rec("a", "2026-12-01", "1.50"),
        rec("b", "2026-12-01", "0.50"),
        rec("a", "2026-12-02", "2.000001"),
    ]
    summary = summarize_ledger(records, daily_cap_usd=Decimal("2"))
    assert [d.breached for d in summary.days] == [False, True]
    assert all(d.cap_micros == 2_000_000 for d in summary.days)
    assert summary.breached_days == (date(2026, 12, 2),)


def test_zero_cap_breaches_on_any_positive_spend():
    summary = summarize_ledger([rec(amount="0"), rec("t2", amount="0.000001")], task_caps_usd={"t1": 0, "t2": 0})
    assert summary.breached_tasks == ("t2",)


def test_large_amounts_stay_exact():
    summary = summarize_ledger([rec(amount="123456789012.345678")] * 3)
    assert summary.total_micros == 3 * 123_456_789_012_345_678
    assert format_micros(summary.total_micros) == "$370370367037.037034"


def test_summarize_does_not_mutate_inputs():
    records = [rec()]
    caps = {"t1": "1"}
    summarize_ledger(records, task_caps_usd=caps, daily_cap_usd="1")
    assert records == [rec()]
    assert caps == {"t1": "1"}


def test_summarize_reports_index_of_malformed_record():
    with pytest.raises(ValueError, match=r"^record 1: amount_usd must be non-negative"):
        summarize_ledger([rec(), rec(amount="-1")])
    with pytest.raises(TypeError, match=r"^record 2: record must be a mapping"):
        summarize_ledger([rec(), rec(), None])


@pytest.mark.parametrize("records", ["abc", b"abc", {"task_id": "t1"}])
def test_summarize_rejects_non_record_iterables(records):
    with pytest.raises(TypeError, match="records must be an iterable of mappings"):
        summarize_ledger(records)


def test_summarize_validates_caps():
    with pytest.raises(TypeError, match="task_caps_usd must be a mapping"):
        summarize_ledger([], task_caps_usd=[("t1", 1)])
    with pytest.raises(ValueError, match="task_caps_usd keys must be non-empty strings"):
        summarize_ledger([], task_caps_usd={"": 1})
    with pytest.raises(ValueError, match=r"task_caps_usd\['t1'\] must be non-negative"):
        summarize_ledger([], task_caps_usd={"t1": "-1"})
    with pytest.raises(TypeError, match="daily_cap_usd must be an int"):
        summarize_ledger([], daily_cap_usd=1.0)
