from __future__ import annotations

import pytest

from repo_ready.csv_schema_type_validator_c23p1 import (
    SUPPORTED_TYPES,
    CellError,
    validate_csv_rows,
)

SCHEMA = {"id": "int", "price": "decimal", "active": "bool", "when": "date"}
HEADER = "id,price,active,when\n"


def _errors(body: str, schema: dict[str, str] | None = None) -> list[CellError]:
    return validate_csv_rows(HEADER + body, SCHEMA if schema is None else schema)


def test_supported_types_are_fixed() -> None:
    assert SUPPORTED_TYPES == ("int", "decimal", "bool", "date")


def test_valid_rows_produce_no_errors() -> None:
    body = "1,1.50,true,2024-02-29\n-7,.5,FALSE,1999-12-31\n+3,3.,False,2000-01-01\n"
    assert _errors(body) == []


def test_header_only_is_valid() -> None:
    assert _errors("") == []


def test_crlf_and_quoted_multiline_fields() -> None:
    text = 'id,price,active,when\r\n"1",1.0,true,2024-01-01\r\n'
    assert validate_csv_rows(text, SCHEMA) == []
    text = 'note,id\r\n"line1\nline2",5\r\n'
    assert validate_csv_rows(text, {"id": "int"}) == []


def test_quoted_field_with_comma_and_escaped_quote() -> None:
    text = 'label,id\n"a, ""b""",x\n'
    errors = validate_csv_rows(text, {"id": "int"})
    assert errors == [CellError(row=1, column="id", value="x", message="expected int")]


def test_row_and_column_numbers_are_exact() -> None:
    body = "1,1.0,true,2024-01-01\nx,1.0,true,2024-01-01\n2,1.0,true,2024-13-01\n"
    assert _errors(body) == [
        CellError(row=2, column="id", value="x", message="expected int"),
        CellError(row=3, column="when", value="2024-13-01", message="invalid ISO date"),
    ]


def test_errors_ordered_by_row_then_schema_order() -> None:
    body = "bad,bad,bad,bad\n"
    cols = [e.column for e in _errors(body)]
    assert cols == ["id", "price", "active", "when"]


@pytest.mark.parametrize("value", ["1.5", "+", "-", "1_000", " 1", "1 ", "0x1f", "1e3", ""])
def test_int_rejects(value: str) -> None:
    errors = validate_csv_rows('id\n"' + value + '"\n', {"id": "int"})
    assert len(errors) == 1 and errors[0].column == "id"


@pytest.mark.parametrize("value", ["0", "-0", "+42", "007", "99999999999999999999"])
def test_int_accepts(value: str) -> None:
    assert validate_csv_rows("id\n" + value + "\n", {"id": "int"}) == []


@pytest.mark.parametrize("value", ["1.5", "-.5", "3.", "+2", "0.000"])
def test_decimal_accepts(value: str) -> None:
    assert validate_csv_rows("p\n" + value + "\n", {"p": "decimal"}) == []


@pytest.mark.parametrize("value", ["nan", "NaN", "Infinity", "-inf", ".", "1,5", "1.2.3", "e5", "1e5"])
def test_decimal_rejects(value: str) -> None:
    errors = validate_csv_rows('p\n"' + value + '"\n', {"p": "decimal"})
    assert errors == [CellError(row=1, column="p", value=value, message="expected decimal")]


@pytest.mark.parametrize("value", ["true", "False", "TRUE", "fAlSe"])
def test_bool_accepts(value: str) -> None:
    assert validate_csv_rows("b\n" + value + "\n", {"b": "bool"}) == []


@pytest.mark.parametrize("value", ["1", "0", "yes", "no", "t", " true"])
def test_bool_rejects(value: str) -> None:
    errors = validate_csv_rows("b\n" + value + "\n", {"b": "bool"})
    assert errors[0].message == "expected bool (true/false)"


@pytest.mark.parametrize("value", ["2024-01-31", "0001-01-01", "9999-12-31"])
def test_date_accepts(value: str) -> None:
    assert validate_csv_rows("d\n" + value + "\n", {"d": "date"}) == []


@pytest.mark.parametrize(
    "value, message",
    [
        ("2024-02-30", "invalid ISO date"),
        ("2023-02-29", "invalid ISO date"),
        ("2024-00-10", "invalid ISO date"),
        ("20240101", "expected ISO date YYYY-MM-DD"),
        ("2024/01/01", "expected ISO date YYYY-MM-DD"),
        ("2024-1-01", "expected ISO date YYYY-MM-DD"),
        ("2024-01-01T00:00", "expected ISO date YYYY-MM-DD"),
        (" 2024-01-01", "expected ISO date YYYY-MM-DD"),
    ],
)
def test_date_rejects(value: str, message: str) -> None:
    errors = validate_csv_rows("d\n" + value + "\n", {"d": "date"})
    assert errors == [CellError(row=1, column="d", value=value, message=message)]


def test_empty_value_is_error_for_every_type() -> None:
    errors = validate_csv_rows("a,b,c,d\n,,,\n", {"a": "int", "b": "decimal", "c": "bool", "d": "date"})
    assert [e.message for e in errors] == ["empty value"] * 4
    assert all(e.value == "" for e in errors)


def test_wrong_field_count_is_row_level_error() -> None:
    text = "a,b\n1,2\n1\n1,2,3\n"
    errors = validate_csv_rows(text, {"a": "int", "b": "int"})
    assert errors == [
        CellError(row=2, column=None, value=None, message="expected 2 fields, got 1"),
        CellError(row=3, column=None, value=None, message="expected 2 fields, got 3"),
    ]


def test_blank_line_is_row_level_error() -> None:
    errors = validate_csv_rows("a\n1\n\n2\n", {"a": "int"})
    assert errors == [CellError(row=2, column=None, value=None, message="expected 1 fields, got 0")]


def test_columns_not_in_schema_are_ignored() -> None:
    text = "name,id,extra\nzed,4,whatever\n"
    assert validate_csv_rows(text, {"id": "int"}) == []


def test_schema_column_order_drives_error_order_not_header_order() -> None:
    text = "when,id\nnope,x\n"
    errors = validate_csv_rows(text, {"id": "int", "when": "date"})
    assert [e.column for e in errors] == ["id", "when"]


def test_cell_error_is_frozen_dataclass() -> None:
    err = CellError(row=1, column="a", value="x", message="m")
    with pytest.raises(AttributeError):
        err.row = 2  # type: ignore[misc]


def test_non_string_input_raises_type_error() -> None:
    with pytest.raises(TypeError):
        validate_csv_rows(b"id\n1\n", {"id": "int"})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        validate_csv_rows(None, {"id": "int"})  # type: ignore[arg-type]


def test_non_mapping_schema_raises_type_error() -> None:
    with pytest.raises(TypeError):
        validate_csv_rows("id\n1\n", ["id"])  # type: ignore[arg-type]


def test_empty_schema_raises_value_error() -> None:
    with pytest.raises(ValueError, match="at least one column"):
        validate_csv_rows("id\n1\n", {})


def test_unsupported_type_raises_value_error() -> None:
    with pytest.raises(ValueError, match="unsupported type 'float' for column 'id'"):
        validate_csv_rows("id\n1\n", {"id": "float"})


def test_empty_input_raises_no_header() -> None:
    with pytest.raises(ValueError, match="no header row"):
        validate_csv_rows("", {"id": "int"})


def test_missing_schema_column_raises_value_error() -> None:
    with pytest.raises(ValueError, match="missing from header: id, when"):
        validate_csv_rows("name\nzed\n", {"id": "int", "when": "date"})


def test_duplicate_header_raises_value_error() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        validate_csv_rows("id,id\n1,2\n", {"id": "int"})


def test_malformed_csv_raises_value_error() -> None:
    with pytest.raises(ValueError, match="malformed CSV"):
        validate_csv_rows('id\n"a"b\n', {"id": "int"})
