"""Tests for repo_ready.d28c_csv_schema_093."""

from __future__ import annotations

import pytest

from repo_ready.d28c_csv_schema_093 import (
    ColumnSpec,
    CsvSchema,
    RowError,
    coerce_value,
    validate_csv,
    validate_header,
    validate_rows,
)


def _schema(**kwargs: bool) -> CsvSchema:
    return CsvSchema(
        (
            ColumnSpec("id", "int", minimum=1),
            ColumnSpec("name"),
            ColumnSpec("score", "float", nullable=True, minimum=0, maximum=100),
            ColumnSpec("active", "bool", required=False),
        ),
        **kwargs,
    )


def _codes(report) -> list[tuple[int, str | None, str]]:
    return [(e.row, e.column, e.code) for e in report.errors]


# --- happy paths -------------------------------------------------------------


def test_valid_document_coerces_values_in_schema_order() -> None:
    text = "name,id,score,active\nada,1,99.5,yes\nbob,2,,FALSE\n"
    report = validate_csv(text, _schema())
    assert report.ok
    assert report.header == ("name", "id", "score", "active")
    assert report.rows == (
        {"id": 1, "name": "ada", "score": 99.5, "active": True},
        {"id": 2, "name": "bob", "score": None, "active": False},
    )
    assert report.format_errors() == []


def test_optional_column_absent_from_header_is_none() -> None:
    report = validate_csv("id,name,score\n7,x,0\n", _schema())
    assert report.ok
    assert report.rows == ({"id": 7, "name": "x", "score": 0.0, "active": None},)


def test_quoted_fields_and_embedded_newlines() -> None:
    text = 'id,name,score\n1,"a, ""b""\nc",1e1\n'
    report = validate_csv(text, _schema())
    assert report.ok
    assert report.rows[0]["name"] == 'a, "b"\nc'
    assert report.rows[0]["score"] == 10.0


def test_custom_delimiter() -> None:
    report = validate_csv("id;name;score\n3;z;5\n", _schema(), delimiter=";")
    assert report.ok
    assert report.rows[0]["id"] == 3


def test_extra_columns_allowed_are_ignored() -> None:
    report = validate_csv("id,extra,name,score\n1,q,n,2\n", _schema(allow_extra_columns=True))
    assert report.ok
    assert "extra" not in report.rows[0]


def test_validate_rows_accepts_presplit_records() -> None:
    report = validate_rows([("id", "name", "score"), ["4", "w", "1.5"]], _schema())
    assert report.ok
    assert report.rows[0] == {"id": 4, "name": "w", "score": 1.5, "active": None}


def test_crlf_and_blank_lines_keep_row_numbers() -> None:
    text = "id,name,score\r\n\r\n1,a,1\r\nx,b,2\r\n"
    report = validate_csv(text, _schema())
    assert _codes(report) == [(4, "id", "invalid_value")]
    assert len(report.rows) == 1


# --- empty inputs ------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "\n", "\n\n\n"])
def test_empty_input_reports_missing_header(text: str) -> None:
    report = validate_csv(text, _schema())
    assert report.header == ()
    assert report.rows == ()
    assert _codes(report) == [(1, None, "empty_header")]


def test_header_only_is_valid_with_no_rows() -> None:
    report = validate_csv("id,name,score", _schema())
    assert report.ok
    assert report.rows == ()


def test_validate_header_rejects_empty_sequence() -> None:
    assert [e.code for e in validate_header([], _schema())] == ["empty_header"]


# --- header errors -----------------------------------------------------------


def test_header_errors_are_sorted_and_stop_row_validation() -> None:
    text = "name,bogus,name, \nbad,row\n"
    report = validate_csv(text, _schema())
    assert report.rows == ()
    assert _codes(report) == [
        (1, "bogus", "unexpected_column"),
        (1, "name", "duplicate_column"),
        (1, None, "blank_column"),
        (1, "id", "missing_column"),
        (1, "score", "missing_column"),
    ]
    assert report.format_errors()[0] == "row 1, column bogus: unexpected_column: column not in schema"


def test_validate_header_ok() -> None:
    assert validate_header(("id", "name", "score", "active"), _schema()) == []


# --- row errors and boundaries -----------------------------------------------


def test_row_errors_are_deterministically_ordered() -> None:
    text = "active,score,name,id\nmaybe,abc,,0\nyes,1\ntrue,101,ok,5\n"
    report = validate_csv(text, _schema())
    assert _codes(report) == [
        (2, "active", "invalid_value"),
        (2, "score", "invalid_value"),
        (2, "name", "empty_value"),
        (2, "id", "invalid_value"),
        (3, None, "field_count"),
        (4, "score", "invalid_value"),
    ]
    assert report.rows == ()
    assert report.format_errors()[4] == "row 3: field_count: expected 4 fields, got 2"
    assert validate_csv(text, _schema()) == report


def test_report_is_independent_of_error_discovery_order() -> None:
    errors = [
        RowError(3, 0, "invalid_value", "id", "m"),
        RowError(2, 1, "invalid_value", "name", "m"),
        RowError(2, -1, "field_count", None, "m"),
    ]
    assert [(e.row, e.column_index) for e in sorted(errors)] == [(2, -1), (2, 1), (3, 0)]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("0", 0.0), ("100", 100.0), ("100.0", 100.0), ("-0", -0.0)],
)
def test_float_bounds_are_inclusive(raw: str, expected: float) -> None:
    column = ColumnSpec("s", "float", minimum=0, maximum=100)
    assert coerce_value(raw, column) == expected


@pytest.mark.parametrize("raw", ["-0.0001", "100.0001"])
def test_float_out_of_bounds(raw: str) -> None:
    with pytest.raises(ValueError):
        coerce_value(raw, ColumnSpec("s", "float", minimum=0, maximum=100))


def test_int_bounds() -> None:
    column = ColumnSpec("n", "int", minimum=-5, maximum=5)
    assert coerce_value("-5", column) == -5
    assert coerce_value("+5", column) == 5
    with pytest.raises(ValueError, match="below minimum"):
        coerce_value("-6", column)
    with pytest.raises(ValueError, match="above maximum"):
        coerce_value("6", column)


def test_large_int_is_exact() -> None:
    assert coerce_value("9" * 30, ColumnSpec("n", "int")) == int("9" * 30)


@pytest.mark.parametrize("raw", [" 1", "1 ", "1.0", "1_000", "", "0x10", "١"])
def test_int_rejects_non_canonical(raw: str) -> None:
    with pytest.raises(ValueError):
        coerce_value(raw, ColumnSpec("n", "int"))


@pytest.mark.parametrize("raw", ["nan", "inf", "-Infinity", "1e999", "1,5", " 2"])
def test_float_rejects_non_finite_and_malformed(raw: str) -> None:
    with pytest.raises(ValueError):
        coerce_value(raw, ColumnSpec("f", "float"))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("true", True), ("YES", True), ("1", True), ("False", False), ("no", False), ("0", False)],
)
def test_bool_words(raw: str, expected: bool) -> None:
    assert coerce_value(raw, ColumnSpec("b", "bool")) is expected


def test_bool_rejects_unknown_word() -> None:
    with pytest.raises(ValueError, match="not a boolean"):
        coerce_value("y", ColumnSpec("b", "bool"))


def test_str_column_preserves_whitespace_and_empty_nullable() -> None:
    assert coerce_value("  x ", ColumnSpec("s")) == "  x "
    assert coerce_value("", ColumnSpec("s", nullable=True)) is None
    with pytest.raises(ValueError, match="required"):
        coerce_value("", ColumnSpec("s"))


# --- malformed records -------------------------------------------------------


def test_malformed_quoting_stops_with_error() -> None:
    text = 'id,name,score\n1,a,1\n2,"bad"x,3\n4,d,4\n'
    report = validate_csv(text, _schema())
    assert _codes(report) == [(3, None, "malformed")]
    assert report.rows == ({"id": 1, "name": "a", "score": 1.0, "active": None},)


def test_unterminated_quote_is_malformed() -> None:
    report = validate_csv('id,name,score\n1,"open,2\n', _schema())
    assert [e.code for e in report.errors] == ["malformed"]


# --- invalid inputs ----------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"name": ""}, ValueError),
        ({"name": " id"}, ValueError),
        ({"name": 3}, ValueError),
        ({"name": "x", "type": "date"}, ValueError),
        ({"name": "x", "required": 1}, TypeError),
        ({"name": "x", "nullable": "no"}, TypeError),
        ({"name": "x", "minimum": 1}, ValueError),
        ({"name": "x", "type": "int", "minimum": True}, TypeError),
        ({"name": "x", "type": "int", "maximum": "9"}, TypeError),
        ({"name": "x", "type": "float", "maximum": float("inf")}, ValueError),
        ({"name": "x", "type": "int", "minimum": 2, "maximum": 1}, ValueError),
    ],
)
def test_column_spec_validation(kwargs: dict, error: type[Exception]) -> None:
    with pytest.raises(error):
        ColumnSpec(**kwargs)


def test_schema_validation() -> None:
    with pytest.raises(ValueError):
        CsvSchema(())
    with pytest.raises(TypeError):
        CsvSchema([ColumnSpec("a")])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        CsvSchema(("a",))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="duplicate"):
        CsvSchema((ColumnSpec("a"), ColumnSpec("a", "int")))
    with pytest.raises(TypeError):
        CsvSchema((ColumnSpec("a"),), allow_extra_columns=None)  # type: ignore[arg-type]


def test_function_argument_validation() -> None:
    schema = _schema()
    with pytest.raises(TypeError):
        validate_csv(b"id", schema)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        validate_csv("id", object())  # type: ignore[arg-type]
    for delimiter in ("", ",,", '"', "\n"):
        with pytest.raises(ValueError):
            validate_csv("id", schema, delimiter=delimiter)
    with pytest.raises(TypeError):
        validate_rows(["id,name"], schema)
    with pytest.raises(TypeError):
        validate_rows([("id", "name", "score"), (1, "a", "2")], schema)  # type: ignore[list-item]
    with pytest.raises(TypeError):
        validate_header("id", schema)
    with pytest.raises(TypeError):
        coerce_value(1, ColumnSpec("n", "int"))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        coerce_value("1", "int")  # type: ignore[arg-type]
