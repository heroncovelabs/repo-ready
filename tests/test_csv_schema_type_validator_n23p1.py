from datetime import date
from decimal import Decimal

import pytest

from repo_ready.csv_schema_type_validator_n23p1 import (
    CellError,
    ColumnSpec,
    parse_value,
    validate_csv,
)

SCHEMA = (
    ColumnSpec("id", "int"),
    ColumnSpec("price", "decimal"),
    ColumnSpec("active", "bool"),
    ColumnSpec("since", "date", required=False),
)


def test_valid_document_parses_typed_rows() -> None:
    text = "id,price,active,since\r\n1,9.99,true,2024-02-29\r\n-2,+0.5,No,\r\n"
    result = validate_csv(text, SCHEMA)
    assert result.is_valid
    assert result.errors == ()
    assert result.rows == (
        {"id": 1, "price": Decimal("9.99"), "active": True, "since": date(2024, 2, 29)},
        {"id": -2, "price": Decimal("0.5"), "active": False, "since": None},
    )


def test_header_order_is_free_and_lf_line_endings_accepted() -> None:
    text = "since,active,price,id\n2000-01-01,1,1E3,7"
    result = validate_csv(text, SCHEMA)
    assert result.errors == ()
    assert result.rows == (
        {"since": date(2000, 1, 1), "active": True, "price": Decimal("1E3"), "id": 7},
    )


def test_quoted_fields_with_commas_quotes_and_newlines() -> None:
    schema = (ColumnSpec("a,b", "int"), ColumnSpec('say "hi"', "bool"))
    text = '"a,b","say ""hi"""\r\n"42","YES"\r\n'
    result = validate_csv(text, schema)
    assert result.errors == ()
    assert result.rows == ({"a,b": 42, 'say "hi"': True},)


def test_header_only_yields_no_rows() -> None:
    result = validate_csv("id,price,active,since\r\n", SCHEMA)
    assert result.is_valid
    assert result.rows == ()


def test_errors_carry_exact_row_and_column() -> None:
    text = (
        "id,price,active,since\r\n"
        "1,1.0,true,2024-01-01\r\n"
        "x,1.0,maybe,2023-02-29\r\n"
        ",abc,false,24-01-01\r\n"
    )
    result = validate_csv(text, SCHEMA)
    assert not result.is_valid
    assert result.rows == ({"id": 1, "price": Decimal("1.0"), "active": True, "since": date(2024, 1, 1)},)
    assert [(e.row, e.column, e.column_name) for e in result.errors] == [
        (3, 1, "id"),
        (3, 3, "active"),
        (3, 4, "since"),
        (4, 1, "id"),
        (4, 2, "price"),
        (4, 4, "since"),
    ]
    assert result.errors[0].message == "invalid int value 'x'"
    assert result.errors[2].message == "invalid date value '2023-02-29', no such calendar date"
    assert result.errors[3].message == "required value is missing"
    assert result.errors[5].message == "invalid date value '24-01-01', expected YYYY-MM-DD"


def test_row_numbers_count_records_not_physical_lines() -> None:
    schema = (ColumnSpec("note", "bool"), ColumnSpec("n", "int"))
    text = 'note,n\r\n"multi\r\nline",1\r\ntrue,bad\r\n'
    errors = validate_csv(text, schema).errors
    assert [(e.row, e.column) for e in errors] == [(2, 1), (3, 2)]


def test_wrong_field_count_is_record_level_error() -> None:
    text = "id,price,active,since\r\n1,2\r\n\r\n1,2,true,,extra\r\n3,4,false,\r\n"
    result = validate_csv(text, SCHEMA)
    assert result.errors == (
        CellError(2, None, None, "expected 4 fields, got 2"),
        CellError(3, None, None, "expected 4 fields, got 0"),
        CellError(4, None, None, "expected 4 fields, got 5"),
    )
    assert result.rows == ({"id": 3, "price": Decimal("4"), "active": False, "since": None},)


def test_header_problems_reported_on_row_one_and_stop_validation() -> None:
    text = "id,id,bogus,active\r\nnot-an-int,x,y,z\r\n"
    result = validate_csv(text, SCHEMA)
    assert result.rows == ()
    assert result.errors == (
        CellError(1, 2, "id", "duplicate header column 'id'"),
        CellError(1, 3, "bogus", "unknown header column 'bogus'"),
        CellError(1, None, "price", "missing header column 'price'"),
        CellError(1, None, "since", "missing header column 'since'"),
    )


def test_empty_text_reports_missing_header() -> None:
    assert validate_csv("", SCHEMA).errors == (CellError(1, None, None, "missing header record"),)


def test_malformed_quoting_is_reported_and_stops_parsing() -> None:
    schema = (ColumnSpec("a", "int"), ColumnSpec("b", "int"))
    text = 'a,b\r\n1,2\r\n"3"x,4\r\n5,6\r\n'
    result = validate_csv(text, schema)
    assert result.rows == ({"a": 1, "b": 2},)
    assert len(result.errors) == 1
    error = result.errors[0]
    assert (error.row, error.column, error.column_name) == (3, None, None)
    assert error.message.startswith("malformed CSV: ")


def test_unterminated_quote_is_reported() -> None:
    schema = (ColumnSpec("a", "int"),)
    result = validate_csv('a\r\n"12', schema)
    assert [(e.row, e.message.startswith("malformed CSV")) for e in result.errors] == [(2, True)]


def test_whitespace_is_never_stripped() -> None:
    schema = (ColumnSpec("n", "int"), ColumnSpec("d", "date"))
    result = validate_csv("n,d\r\n 1,2024-01-01 \r\n", schema)
    assert [(e.column, e.message) for e in result.errors] == [
        (1, "invalid int value ' 1'"),
        (2, "invalid date value '2024-01-01 ', expected YYYY-MM-DD"),
    ]


def test_optional_empty_cell_is_none_but_required_is_error() -> None:
    schema = (ColumnSpec("a", "decimal", required=False), ColumnSpec("b", "decimal"))
    result = validate_csv("a,b\r\n,\r\n,1\r\n", schema)
    assert result.errors == (CellError(2, 2, "b", "required value is missing"),)
    assert result.rows == ({"a": None, "b": Decimal("1")},)


def test_output_is_deterministic() -> None:
    text = "id,price,active,since\r\nx,y,z,w\r\n1,2,true,\r\n"
    assert validate_csv(text, SCHEMA) == validate_csv(text, SCHEMA)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("0", 0), ("+17", 17), ("-005", -5), ("123456789012345678901", 123456789012345678901)],
)
def test_parse_int_valid(raw: str, expected: int) -> None:
    assert parse_value(raw, "int") == expected


@pytest.mark.parametrize("raw", ["1.0", "1_000", "٣", "1e3", "+", "--1", "0x10", "1 "])
def test_parse_int_invalid(raw: str) -> None:
    with pytest.raises(ValueError, match="invalid int value"):
        parse_value(raw, "int")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("1", "1"), ("-1.50", "-1.50"), (".5", "0.5"), ("5.", "5"), ("2.5E-3", "0.0025"), ("+0", "0")],
)
def test_parse_decimal_valid(raw: str, expected: str) -> None:
    assert parse_value(raw, "decimal") == Decimal(expected)


def test_parse_decimal_preserves_exponent() -> None:
    value = parse_value("-1.50", "decimal")
    assert isinstance(value, Decimal)
    assert str(value) == "-1.50"


@pytest.mark.parametrize("raw", ["NaN", "Infinity", "-inf", "1,5", ".", "1e", "1_0.0", "$1"])
def test_parse_decimal_invalid(raw: str) -> None:
    with pytest.raises(ValueError, match="invalid decimal value"):
        parse_value(raw, "decimal")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("true", True), ("TRUE", True), ("Yes", True), ("1", True), ("false", False), ("NO", False), ("0", False)],
)
def test_parse_bool_valid(raw: str, expected: bool) -> None:
    assert parse_value(raw, "bool") is expected


@pytest.mark.parametrize("raw", ["t", "f", "y", "2", "on", "off", " true", "truee"])
def test_parse_bool_invalid(raw: str) -> None:
    with pytest.raises(ValueError, match="invalid bool value"):
        parse_value(raw, "bool")


def test_parse_date_valid() -> None:
    assert parse_value("1999-12-31", "date") == date(1999, 12, 31)


@pytest.mark.parametrize("raw", ["20240101", "2024-1-01", "2024-01-01T00:00", "2024/01/01", "2024-W01-1"])
def test_parse_date_rejects_non_calendar_forms(raw: str) -> None:
    with pytest.raises(ValueError, match="expected YYYY-MM-DD"):
        parse_value(raw, "date")


@pytest.mark.parametrize("raw", ["2023-02-29", "2024-13-01", "2024-04-31", "0000-01-01"])
def test_parse_date_rejects_impossible_dates(raw: str) -> None:
    with pytest.raises(ValueError, match="no such calendar date"):
        parse_value(raw, "date")


def test_parse_value_unknown_type() -> None:
    with pytest.raises(ValueError, match="unknown column type"):
        parse_value("1", "float")  # type: ignore[arg-type]


def test_text_must_be_str() -> None:
    with pytest.raises(TypeError, match="text must be str"):
        validate_csv(b"id\r\n1\r\n", SCHEMA)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("schema", "error", "match"),
    [
        ("id", TypeError, "sequence of ColumnSpec"),
        ({"id": "int"}, TypeError, "sequence of ColumnSpec"),
        ((), ValueError, "at least one column"),
        (("id",), TypeError, "must be ColumnSpec"),
        ((ColumnSpec("", "int"),), ValueError, "non-empty strings"),
        ((ColumnSpec("a", "float"),), ValueError, "unknown type 'float'"),  # type: ignore[arg-type]
        ((ColumnSpec("a", "int"), ColumnSpec("a", "bool")), ValueError, "duplicate column name 'a'"),
    ],
)
def test_invalid_schema_raises(schema: object, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        validate_csv("a\r\n1\r\n", schema)  # type: ignore[arg-type]
