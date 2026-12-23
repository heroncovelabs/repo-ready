import dataclasses
from datetime import date
from decimal import Decimal

import pytest

from repo_ready.csv_schema_type_validator_a23p1 import (
    CellError,
    ColumnSpec,
    CsvSchemaError,
    ValidationReport,
    parse_cell,
    validate_csv,
)

SCHEMA = (
    ColumnSpec("id", "int"),
    ColumnSpec("price", "decimal"),
    ColumnSpec("active", "bool"),
    ColumnSpec("since", "date", required=False),
)


def test_valid_csv_has_no_errors() -> None:
    text = "id,price,active,since\r\n1,9.99,true,2024-02-29\r\n2,-0.5,0,\r\n"
    report = validate_csv(text, SCHEMA)
    assert report == ValidationReport(rows_checked=2, errors=())
    assert report.ok


def test_header_only_checks_zero_rows() -> None:
    report = validate_csv("id,price,active,since\n", SCHEMA)
    assert report.rows_checked == 0
    assert report.ok


def test_header_order_is_free() -> None:
    text = "since,active,price,id\n2024-01-01,FALSE,1,7\n"
    assert validate_csv(text, SCHEMA).ok


def test_quoted_fields_with_commas_quotes_and_newlines() -> None:
    schema = (ColumnSpec("id", "int"), ColumnSpec("amount", "decimal"))
    text = 'id,amount,note\r\n"1","2.50","a, ""b""\r\nc"\r\n2,x,ok\r\n'
    report = validate_csv(text, schema, allow_extra_columns=True)
    assert report.rows_checked == 2
    assert report.errors == (
        CellError(3, "amount", "x", "expected a decimal number, got 'x'"),
    )


def test_errors_report_exact_row_and_column_in_order() -> None:
    text = (
        "id,price,active,since\n"
        "1,1.00,true,2024-01-01\n"
        "x,1.00,maybe,2024-13-01\n"
        "3,abc,true,\n"
    )
    report = validate_csv(text, SCHEMA)
    assert not report.ok
    assert [(e.row, e.column, e.value) for e in report.errors] == [
        (3, "id", "x"),
        (3, "active", "maybe"),
        (3, "since", "2024-13-01"),
        (4, "price", "abc"),
    ]


def test_output_is_deterministic() -> None:
    text = "id,price,active,since\nx,y,z,w\n1,2,3,4\n"
    assert validate_csv(text, SCHEMA) == validate_csv(text, SCHEMA)


def test_missing_required_value() -> None:
    report = validate_csv("id,price,active,since\n,1,true,\n", SCHEMA)
    assert report.errors == (CellError(2, "id", "", "missing required value"),)


def test_wrong_field_count_is_a_row_error() -> None:
    text = "id,price,active,since\n1,2,true\n1,2,true,2024-01-01,extra\n\n"
    report = validate_csv(text, SCHEMA)
    assert report.rows_checked == 3
    assert report.errors == (
        CellError(2, None, "1,2,true", "expected 4 fields, got 3"),
        CellError(3, None, "1,2,true,2024-01-01,extra", "expected 4 fields, got 5"),
        CellError(4, None, "", "expected 4 fields, got 0"),
    )


def test_quoted_multiline_field_counts_as_one_row() -> None:
    schema = (ColumnSpec("id", "int"),)
    text = 'id,note\n1,"line1\nline2"\nbad,x\n'
    report = validate_csv(text, schema, allow_extra_columns=True)
    assert [(e.row, e.column) for e in report.errors] == [(3, "id")]


def test_leading_bom_is_ignored() -> None:
    schema = (ColumnSpec("id", "int"),)
    assert validate_csv("\N{ZERO WIDTH NO-BREAK SPACE}id\n1\n", schema).ok


def test_extra_columns_rejected_by_default() -> None:
    with pytest.raises(CsvSchemaError, match="unexpected columns: note"):
        validate_csv("id,note\n1,x\n", (ColumnSpec("id", "int"),))


def test_extra_columns_ignored_when_allowed() -> None:
    report = validate_csv(
        "id,note\n1,anything\n", (ColumnSpec("id", "int"),), allow_extra_columns=True
    )
    assert report.ok


@pytest.mark.parametrize(
    ("value", "expected"),
    [("0", 0), ("42", 42), ("-7", -7), ("+3", 3), ("007", 7)],
)
def test_parse_int_valid(value: str, expected: int) -> None:
    assert parse_cell(value, "int") == expected


@pytest.mark.parametrize("value", ["1.0", " 1", "1 ", "1_000", "", "+", "١", "0x1"])
def test_parse_int_invalid(value: str) -> None:
    with pytest.raises(ValueError, match="expected an integer"):
        parse_cell(value, "int")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1", Decimal("1")),
        ("3.50", Decimal("3.50")),
        ("-.5", Decimal("-0.5")),
        ("+2.", Decimal("2")),
        ("0.1", Decimal("0.1")),
    ],
)
def test_parse_decimal_valid(value: str, expected: Decimal) -> None:
    result = parse_cell(value, "decimal")
    assert isinstance(result, Decimal)
    assert result == expected


@pytest.mark.parametrize(
    "value", ["NaN", "Infinity", "1e5", "1,5", ".", "-", "1.2.3", " 1.0", ""]
)
def test_parse_decimal_invalid(value: str) -> None:
    with pytest.raises(ValueError, match="expected a decimal number"):
        parse_cell(value, "decimal")


@pytest.mark.parametrize(
    ("value", "expected"),
    [("true", True), ("TRUE", True), ("True", True), ("1", True),
     ("false", False), ("False", False), ("0", False)],
)
def test_parse_bool_valid(value: str, expected: bool) -> None:
    assert parse_cell(value, "bool") is expected


@pytest.mark.parametrize("value", ["yes", "no", "t", "2", " true", ""])
def test_parse_bool_invalid(value: str) -> None:
    with pytest.raises(ValueError, match="expected a boolean"):
        parse_cell(value, "bool")


def test_parse_date_valid() -> None:
    assert parse_cell("2024-02-29", "date") == date(2024, 2, 29)


@pytest.mark.parametrize("value", ["20240101", "2024-1-01", "2024/01/01", "2024-01-01T00:00", ""])
def test_parse_date_wrong_format(value: str) -> None:
    with pytest.raises(ValueError, match="expected an ISO date"):
        parse_cell(value, "date")


@pytest.mark.parametrize("value", ["2023-02-29", "2024-00-10", "2024-04-31"])
def test_parse_date_impossible_calendar_date(value: str) -> None:
    with pytest.raises(ValueError, match="invalid calendar date"):
        parse_cell(value, "date")


def test_parse_cell_unknown_type() -> None:
    with pytest.raises(CsvSchemaError, match="unsupported column type 'float'"):
        parse_cell("1.0", "float")  # type: ignore[arg-type]


def test_empty_input_raises() -> None:
    with pytest.raises(CsvSchemaError, match="empty"):
        validate_csv("", SCHEMA)


def test_non_str_input_raises_type_error() -> None:
    with pytest.raises(TypeError, match="text must be str"):
        validate_csv(b"id\n1\n", SCHEMA)  # type: ignore[arg-type]


def test_malformed_csv_raises() -> None:
    with pytest.raises(CsvSchemaError, match="malformed CSV"):
        validate_csv('id\n"1\n', (ColumnSpec("id", "int"),))


def test_missing_header_column_raises() -> None:
    with pytest.raises(CsvSchemaError, match="missing columns: active, since"):
        validate_csv("id,price\n1,2\n", SCHEMA)


def test_duplicate_header_column_raises() -> None:
    with pytest.raises(CsvSchemaError, match="duplicate header column 'id'"):
        validate_csv("id,id\n1,2\n", (ColumnSpec("id", "int"),))


@pytest.mark.parametrize(
    ("schema", "message"),
    [
        ((), "at least one column"),
        ((ColumnSpec("", "int"),), "non-empty"),
        ((ColumnSpec("a", "float"),), "unsupported column type 'float'"),  # type: ignore[arg-type]
        ((ColumnSpec("a", "int"), ColumnSpec("a", "bool")), "duplicate schema column 'a'"),
        ((("a", "int"),), "must be ColumnSpec"),
    ],
)
def test_invalid_schema_raises(schema: tuple, message: str) -> None:
    with pytest.raises(CsvSchemaError, match=message):
        validate_csv("a\n1\n", schema)


def test_schema_error_is_value_error() -> None:
    assert issubclass(CsvSchemaError, ValueError)


def test_results_are_frozen() -> None:
    report = validate_csv("id\n1\n", (ColumnSpec("id", "int"),))
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.rows_checked = 5  # type: ignore[misc]
