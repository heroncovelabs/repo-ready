from __future__ import annotations

import pytest

from repo_ready.d28c_csv_schema_163 import (
    ColumnSpec,
    CsvSchema,
    RowError,
    ValidationReport,
    coerce_value,
    validate_csv,
    validate_header,
)


def _schema(**kwargs: bool) -> CsvSchema:
    return CsvSchema(
        (
            ColumnSpec("id", "int"),
            ColumnSpec("name"),
            ColumnSpec("score", "float", required=False),
            ColumnSpec("active", "bool", required=False),
        ),
        **kwargs,
    )


def _codes(report: ValidationReport) -> list[tuple[int, str | None, str]]:
    return [(error.line, error.column, error.code) for error in report.errors]


# --- happy paths -----------------------------------------------------------


def test_valid_csv_coerces_values_in_schema_order() -> None:
    text = "active,score,name,id\ntrue,1.5,Ada,1\nNO,-2e3,Bob,+2\n"
    report = validate_csv(text, _schema())
    assert report.ok
    assert report.header == ("active", "score", "name", "id")
    assert report.rows == (
        {"id": 1, "name": "Ada", "score": 1.5, "active": True},
        {"id": 2, "name": "Bob", "score": -2000.0, "active": False},
    )
    assert list(report.rows[0]) == ["id", "name", "score", "active"]


def test_optional_columns_may_be_absent_or_empty() -> None:
    report = validate_csv("id,name,score\n7,Cy,\n", _schema())
    assert report.ok
    assert report.rows == ({"id": 7, "name": "Cy", "score": None, "active": None},)


def test_header_only_yields_no_rows() -> None:
    report = validate_csv("id,name", _schema())
    assert report.ok
    assert report.rows == ()


def test_bom_blank_lines_and_quoted_fields() -> None:
    text = chr(0xFEFF) + 'id,name\r\n\r\n1,"Smith, J"\r\n\n2,"multi\nline"\r\n'
    report = validate_csv(text, _schema())
    assert report.ok
    assert [row["name"] for row in report.rows] == ["Smith, J", "multi\nline"]


def test_extra_columns_allowed_when_configured() -> None:
    report = validate_csv("id,name,notes\n1,Ada,x\n", _schema(allow_extra_columns=True))
    assert report.ok
    assert report.rows == ({"id": 1, "name": "Ada", "score": None, "active": None},)


# --- coerce_value ----------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "type_name", "expected"),
    [
        ("  hi ", "str", "  hi "),
        ("0", "int", 0),
        (" -42 ", "int", -42),
        ("9" * 30, "int", int("9" * 30)),
        (".5", "float", 0.5),
        ("3.", "float", 3.0),
        ("1E-3", "float", 0.001),
        ("Yes", "bool", True),
        ("0", "bool", False),
    ],
)
def test_coerce_value_accepts(raw: str, type_name: str, expected: object) -> None:
    assert coerce_value(raw, type_name) == expected


@pytest.mark.parametrize(
    ("raw", "type_name"),
    [
        ("1.0", "int"),
        ("1_000", "int"),
        ("", "int"),
        ("abc", "float"),
        ("nan", "float"),
        ("inf", "float"),
        ("1e999", "float"),
        ("maybe", "bool"),
        ("x", "date"),
    ],
)
def test_coerce_value_rejects(raw: str, type_name: str) -> None:
    with pytest.raises(ValueError):
        coerce_value(raw, type_name)


def test_coerce_value_requires_string() -> None:
    with pytest.raises(TypeError):
        coerce_value(1, "int")  # type: ignore[arg-type]


# --- header validation -----------------------------------------------------


def test_header_errors_are_ordered_and_fatal() -> None:
    report = validate_csv("name,,name,extra\nnot,checked,at,all\n", _schema())
    assert not report.ok
    assert report.rows == ()
    assert _codes(report) == [
        (1, None, "blank_column"),
        (1, "name", "duplicate_column"),
        (1, "extra", "unknown_column"),
        (1, "id", "missing_column"),
    ]


def test_validate_header_direct() -> None:
    assert validate_header(["id", "name"], _schema()) == []
    errors = validate_header(("name",), _schema(), line=3)
    assert errors == [RowError(3, "id", "missing_column", "required column is absent")]


def test_header_line_accounts_for_leading_blank_lines() -> None:
    report = validate_csv("\n\nname\n", _schema())
    assert _codes(report) == [(3, "id", "missing_column")]


@pytest.mark.parametrize("text", ["", "\n\n", "\r\n"])
def test_empty_input_reports_missing_header(text: str) -> None:
    report = validate_csv(text, _schema())
    assert report.header == ()
    assert _codes(report) == [(1, None, "missing_header")]


# --- row validation --------------------------------------------------------


def test_row_errors_follow_line_then_column_order() -> None:
    text = (
        "score,name,id,active\n"
        "x,Ada,one,maybe\n"
        "1,,2,true\n"
        "1,2\n"
        "2.5,Ok,3,false\n"
    )
    report = validate_csv(text, _schema())
    assert _codes(report) == [
        (2, "score", "invalid_float"),
        (2, "id", "invalid_int"),
        (2, "active", "invalid_bool"),
        (3, "name", "missing_value"),
        (4, None, "field_count"),
    ]
    assert report.rows == ({"id": 3, "name": "Ok", "score": 2.5, "active": False},)
    assert report.errors[3].message == "value is required"
    assert report.errors[4].message == "expected 4 fields, found 2"


def test_too_many_fields_is_malformed() -> None:
    report = validate_csv("id,name\n1,a,b\n", _schema())
    assert _codes(report) == [(2, None, "field_count")]


def test_whitespace_only_required_value_is_missing() -> None:
    report = validate_csv("id,name\n1,   \n", _schema())
    assert _codes(report) == [(2, "name", "missing_value")]


def test_unterminated_quote_reports_malformed_record_after_prior_rows() -> None:
    report = validate_csv('id,name\n1,Ada\nx,"open\n', _schema())
    assert report.rows == ({"id": 1, "name": "Ada", "score": None, "active": None},)
    assert [error.code for error in report.errors] == ["malformed_record"]
    assert report.errors[0].column is None


def test_report_is_deterministic_and_formats() -> None:
    text = "id,name\nx,\n"
    first = validate_csv(text, _schema())
    assert first == validate_csv(text, _schema())
    assert first.format_errors() == [
        "line 2, column 'id': invalid_int: not an integer: 'x'",
        "line 2, column 'name': missing_value: value is required",
    ]
    assert RowError(5, None, "field_count", "bad").format() == "line 5: field_count: bad"


# --- invalid inputs --------------------------------------------------------


def test_validate_csv_rejects_bad_argument_types() -> None:
    with pytest.raises(TypeError):
        validate_csv(b"id\n", _schema())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        validate_csv("id\n", {"id": "int"})  # type: ignore[arg-type]


def test_validate_header_rejects_bad_argument_types() -> None:
    with pytest.raises(TypeError):
        validate_header("id,name", _schema())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        validate_header(["id", 1], _schema())  # type: ignore[list-item]
    with pytest.raises(TypeError):
        validate_header(["id"], None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "exc"),
    [
        ({"name": ""}, ValueError),
        ({"name": "  "}, ValueError),
        ({"name": 3}, ValueError),
        ({"name": "a", "type": "date"}, ValueError),
        ({"name": "a", "required": "yes"}, TypeError),
    ],
)
def test_column_spec_validation(kwargs: dict[str, object], exc: type[Exception]) -> None:
    with pytest.raises(exc):
        ColumnSpec(**kwargs)  # type: ignore[arg-type]


def test_schema_validation() -> None:
    with pytest.raises(ValueError):
        CsvSchema(())
    with pytest.raises(ValueError):
        CsvSchema((ColumnSpec("a"), ColumnSpec("a", "int")))
    with pytest.raises(TypeError):
        CsvSchema(("a",))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        CsvSchema("a")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        CsvSchema((ColumnSpec("a"),), allow_extra_columns=1)  # type: ignore[arg-type]


def test_schema_normalizes_list_and_looks_up_columns() -> None:
    schema = CsvSchema([ColumnSpec("a"), ColumnSpec("b", "int")])
    assert schema.columns == (ColumnSpec("a"), ColumnSpec("b", "int"))
    assert schema.column("b") == ColumnSpec("b", "int")
    assert schema.column("c") is None
