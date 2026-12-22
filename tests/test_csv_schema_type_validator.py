from datetime import date
from decimal import Decimal

import pytest

from repo_ready.csv_schema_type_validator import (
    ColumnSpec,
    CsvCellError,
    parse_schema,
    validate_csv,
)

SCHEMA = {"id": "int", "price": "decimal", "active": "bool", "since": "date"}


def test_parse_schema_reads_types_and_optional_suffix() -> None:
    assert parse_schema({"id": "int", "note": "str?"}) == (
        ColumnSpec("id", "int", True),
        ColumnSpec("note", "str", False),
    )


@pytest.mark.parametrize(
    ("schema", "error"),
    [
        ([("id", "int")], TypeError),
        ({}, ValueError),
        ({"": "int"}, ValueError),
        ({1: "int"}, TypeError),
        ({"id": int}, TypeError),
        ({"id": "float"}, ValueError),
        ({"id": "?"}, ValueError),
    ],
)
def test_parse_schema_rejects_malformed_schema(schema: object, error: type) -> None:
    with pytest.raises(error):
        parse_schema(schema)  # type: ignore[arg-type]


def test_valid_rows_are_typed() -> None:
    text = "id,price,active,since\r\n1,9.99,true,2024-02-29\r\n-2,+0,No,1999-12-31\r\n"
    result = validate_csv(text, SCHEMA)
    assert result.ok
    assert result.errors == ()
    assert result.rows == (
        {"id": 1, "price": Decimal("9.99"), "active": True, "since": date(2024, 2, 29)},
        {"id": -2, "price": Decimal("0"), "active": False, "since": date(1999, 12, 31)},
    )


def test_header_only_yields_no_rows() -> None:
    result = validate_csv("id,price,active,since\n", SCHEMA)
    assert result.ok
    assert result.rows == ()


def test_row_values_follow_schema_order_and_extra_columns_are_ignored() -> None:
    result = validate_csv("extra,b,a\nx,2,1\n", {"a": "int", "b": "int"})
    assert result.rows == ({"a": 1, "b": 2},)
    assert list(result.rows[0]) == ["a", "b"]


def test_quoted_fields_with_commas_quotes_and_newlines() -> None:
    text = 'id,note\n1,"a, ""quoted""\nline"\n2,plain\n'
    result = validate_csv(text, {"id": "int", "note": "str"})
    assert result.rows == ({"id": 1, "note": 'a, "quoted"\nline'}, {"id": 2, "note": "plain"})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("TRUE", True),
        ("Yes", True),
        ("1", True),
        ("false", False),
        ("no", False),
        ("0", False),
    ],
)
def test_bool_spellings(raw: str, expected: bool) -> None:
    assert validate_csv(f"flag\n{raw}\n", {"flag": "bool"}).rows == ({"flag": expected},)


@pytest.mark.parametrize("raw", ["-1.50", "+.5", "12", "0.000"])
def test_decimal_accepts_plain_numbers(raw: str) -> None:
    result = validate_csv(f"amount\n{raw}\n", {"amount": "decimal"})
    assert result.rows == ({"amount": Decimal(raw)},)


@pytest.mark.parametrize(
    ("column_type", "raw", "message"),
    [
        ("int", "1.0", "expected an integer"),
        ("int", " 1", "expected an integer"),
        ("int", "1_000", "expected an integer"),
        ("int", "١", "expected an integer"),
        ("decimal", "1e3", "expected a decimal number"),
        ("decimal", "NaN", "expected a decimal number"),
        ("decimal", "1.", "expected a decimal number"),
        ("decimal", "1,5", "expected a decimal number"),
        ("bool", "y", "expected a boolean (true/false, yes/no, 1/0)"),
        ("date", "20240101", "expected an ISO date YYYY-MM-DD"),
        ("date", "2024-1-01", "expected an ISO date YYYY-MM-DD"),
        ("date", "2024-01-01T00:00", "expected an ISO date YYYY-MM-DD"),
        ("date", "2023-02-29", "not a valid calendar date"),
        ("date", "2024-13-01", "not a valid calendar date"),
    ],
)
def test_invalid_values_report_messages(column_type: str, raw: str, message: str) -> None:
    result = validate_csv(f'value\n"{raw}"\n', {"value": column_type})
    assert result.rows == ()
    assert result.errors == (CsvCellError(1, 2, "value", raw, message),)


def test_errors_are_collected_with_exact_rows_and_columns() -> None:
    text = (
        "since,id,active,price\n"
        "2024-01-01,1,true,1.00\n"
        "2024-02-30,x,true,abc\n"
        "2024-01-03,3,maybe,3.00\n"
    )
    result = validate_csv(text, SCHEMA)
    assert not result.ok
    assert result.rows == (
        {"id": 1, "price": Decimal("1.00"), "active": True, "since": date(2024, 1, 1)},
    )
    assert result.errors == (
        CsvCellError(2, 3, "since", "2024-02-30", "not a valid calendar date"),
        CsvCellError(2, 3, "id", "x", "expected an integer"),
        CsvCellError(2, 3, "price", "abc", "expected a decimal number"),
        CsvCellError(3, 4, "active", "maybe", "expected a boolean (true/false, yes/no, 1/0)"),
    )


def test_line_tracks_multiline_records() -> None:
    text = 'id,note\n1,"two\nlines"\nbad,x\n'
    result = validate_csv(text, {"id": "int", "note": "str"})
    assert result.errors == (CsvCellError(2, 4, "id", "bad", "expected an integer"),)


def test_empty_cells_respect_required_flag() -> None:
    result = validate_csv("id,price\n,\n1,\n", {"id": "int", "price": "decimal?"})
    assert result.rows == ({"id": 1, "price": None},)
    assert result.errors == (CsvCellError(1, 2, "id", "", "value is required"),)


def test_field_count_mismatch_is_a_row_level_error() -> None:
    result = validate_csv("a,b\n1\n1,2,3\n\n4,5\n", {"a": "int", "b": "int"})
    assert result.rows == ({"a": 4, "b": 5},)
    assert result.errors == (
        CsvCellError(1, 2, "", "", "expected 2 fields, got 1"),
        CsvCellError(2, 3, "", "", "expected 2 fields, got 3"),
        CsvCellError(3, 4, "", "", "expected 2 fields, got 0"),
    )


def test_result_is_deterministic() -> None:
    text = "id,active\nx,maybe\n2,yes\n"
    schema = {"id": "int", "active": "bool"}
    assert validate_csv(text, schema) == validate_csv(text, schema)


def test_rejects_non_string_text() -> None:
    with pytest.raises(TypeError, match="text must be a string"):
        validate_csv(b"id\n1\n", {"id": "int"})  # type: ignore[arg-type]


def test_rejects_empty_text() -> None:
    with pytest.raises(ValueError, match="no header row"):
        validate_csv("", {"id": "int"})


def test_rejects_header_missing_schema_columns() -> None:
    with pytest.raises(ValueError, match="missing schema columns: price, active"):
        validate_csv("id,since\n", SCHEMA)


def test_rejects_duplicate_header_columns() -> None:
    with pytest.raises(ValueError, match="duplicate header columns: id"):
        validate_csv("id,id\n1,2\n", {"id": "int"})


def test_rejects_malformed_quoting() -> None:
    with pytest.raises(ValueError, match="malformed CSV at line 2"):
        validate_csv('id\n"1"x\n', {"id": "int"})
