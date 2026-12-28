from __future__ import annotations

import pytest

from repo_ready.d28c_csv_schema_193 import (
    ColumnSpec,
    RowError,
    Schema,
    ValidationReport,
    validate_csv,
    validate_header,
    validate_rows,
)


def _schema(**kwargs: object) -> Schema:
    return Schema(
        (
            ColumnSpec("id", "int", min_value=1),
            ColumnSpec("name"),
            ColumnSpec("score", "float", nullable=True, min_value=0, max_value=100),
            ColumnSpec("active", "bool", required=False),
        ),
        **kwargs,
    )


def _codes(report: ValidationReport) -> list[tuple[int, str | None, str]]:
    return [(error.row, error.column, error.code) for error in report.errors]


# Happy paths


def test_valid_csv_coerces_values_in_schema_order() -> None:
    text = "name,id,score,active\nAda,1,99.5,yes\nBob,2,,FALSE\n"
    report = validate_csv(text, _schema())
    assert report.ok
    assert report.header == ("name", "id", "score", "active")
    assert report.rows == (
        {"id": 1, "name": "Ada", "score": 99.5, "active": True},
        {"id": 2, "name": "Bob", "score": None, "active": False},
    )
    assert list(report.rows[0]) == ["id", "name", "score", "active"]
    assert report.rows_checked == 2
    assert report.invalid_rows == ()


def test_missing_optional_column_maps_to_none() -> None:
    report = validate_csv("id,name,score\n7,Cy,0\n", _schema())
    assert report.ok
    assert report.rows == ({"id": 7, "name": "Cy", "score": 0.0, "active": None},)


def test_header_only_input_is_valid_with_no_rows() -> None:
    report = validate_csv("id,name,score\n", _schema())
    assert report.ok
    assert report.rows == ()
    assert report.rows_checked == 0


def test_values_and_header_are_stripped_and_bom_removed() -> None:
    text = "\N{BYTE ORDER MARK} id , name ,score\n 3 ,  Dee  , 1e1 \n"
    report = validate_csv(text, _schema())
    assert report.ok
    assert report.header == ("id", "name", "score")
    assert report.rows[0] == {"id": 3, "name": "Dee", "score": 10.0, "active": None}


def test_quoted_fields_with_delimiters_and_newlines() -> None:
    text = 'id,name,score\n1,"Smith, J\nJr",5\n'
    report = validate_csv(text, _schema())
    assert report.ok
    assert report.rows[0]["name"] == "Smith, J\nJr"


def test_custom_delimiter() -> None:
    report = validate_csv("id;name;score\n1;Ann;2\n", _schema(), delimiter=";")
    assert report.ok
    assert report.rows[0]["score"] == 2.0


def test_blank_lines_are_skipped_but_counted_in_row_numbers() -> None:
    text = "id,name,score\n\n1,Ann,2\n\nx,Bo,3\n"
    report = validate_csv(text, _schema())
    assert report.rows_checked == 2
    assert _codes(report) == [(5, "id", "invalid_int")]


def test_extra_columns_allowed_are_ignored() -> None:
    report = validate_csv("id,name,score,note\n1,Ann,2,hi\n", _schema(allow_extra_columns=True))
    assert report.ok
    assert "note" not in report.rows[0]


def test_validate_rows_accepts_records() -> None:
    report = validate_rows([["id", "name", "score"], ("4", "Eve", "")], _schema())
    assert report.ok
    assert report.rows[0]["score"] is None


# Boundary values


@pytest.mark.parametrize(
    ("score", "ok"),
    [("0", True), ("100", True), ("100.0", True), ("-0.001", False), ("100.01", False)],
)
def test_inclusive_float_bounds(score: str, ok: bool) -> None:
    report = validate_csv(f"id,name,score\n1,A,{score}\n", _schema())
    assert report.ok is ok
    if not ok:
        assert _codes(report) == [(2, "score", "out_of_range")]


@pytest.mark.parametrize(("value", "ok"), [("1", True), ("+1", True), ("0", False), ("-5", False)])
def test_int_minimum_bound(value: str, ok: bool) -> None:
    report = validate_csv(f"id,name,score\n{value},A,1\n", _schema())
    assert report.ok is ok


def test_large_integers_are_exact() -> None:
    big = "9" * 40
    report = validate_csv(f"id,name,score\n{big},A,1\n", _schema())
    assert report.rows[0]["id"] == int(big)


# Malformed records and value errors


@pytest.mark.parametrize(
    ("value", "code"),
    [
        ("1.5", "invalid_int"),
        ("1_000", "invalid_int"),
        ("abc", "invalid_int"),
    ],
)
def test_invalid_int_values(value: str, code: str) -> None:
    report = validate_csv(f"id,name,score\n{value},A,1\n", _schema())
    assert _codes(report) == [(2, "id", code)]


@pytest.mark.parametrize("value", ["nan", "inf", "1e999", "1_0", "1.2.3", "--1"])
def test_invalid_float_values(value: str) -> None:
    report = validate_csv(f"id,name,score\n1,A,{value}\n", _schema())
    assert _codes(report) == [(2, "score", "invalid_float")]


def test_invalid_bool_value() -> None:
    report = validate_csv("id,name,score,active\n1,A,1,maybe\n", _schema())
    assert _codes(report) == [(2, "active", "invalid_bool")]


def test_empty_non_nullable_value() -> None:
    report = validate_csv("id,name,score\n1,  ,1\n", _schema())
    assert _codes(report) == [(2, "name", "empty_value")]


def test_field_count_mismatch_is_reported_once() -> None:
    text = "id,name,score\n1,A\n2,B,3,4\n3,C,5\n"
    report = validate_csv(text, _schema())
    assert _codes(report) == [(2, None, "field_count"), (3, None, "field_count")]
    assert report.errors[0].message == "expected 3 fields, got 2"
    assert report.invalid_rows == (2, 3)
    assert report.rows == ({"id": 3, "name": "C", "score": 5.0, "active": None},)
    assert report.rows_checked == 3


def test_unterminated_quote_is_malformed_csv() -> None:
    report = validate_csv('id,name,score\n1,"open,2\n', _schema())
    assert [error.code for error in report.errors] == ["malformed_csv"]
    assert report.rows == ()


def test_errors_are_ordered_by_row_then_header_position() -> None:
    text = "score,name,id\nbad,,0\n5,ok,x\n"
    report = validate_csv(text, _schema())
    assert _codes(report) == [
        (2, "score", "invalid_float"),
        (2, "name", "empty_value"),
        (2, "id", "out_of_range"),
        (3, "id", "invalid_int"),
    ]
    assert report.invalid_rows == (2, 3)


def test_report_is_deterministic_and_serializable() -> None:
    text = "id,name,score\n0,A,1\n2,B,200\n"
    first = validate_csv(text, _schema()).as_dict()
    assert first == validate_csv(text, _schema()).as_dict()
    assert first == {
        "ok": False,
        "header": ["id", "name", "score"],
        "rows_checked": 2,
        "valid_rows": 0,
        "invalid_rows": [2, 3],
        "errors": [
            {"row": 2, "column": "id", "code": "out_of_range", "message": "0 is below minimum 1"},
            {
                "row": 3,
                "column": "score",
                "code": "out_of_range",
                "message": "200 is above maximum 100",
            },
        ],
    }


# Header errors


def test_empty_input() -> None:
    report = validate_csv("", _schema())
    assert _codes(report) == [(1, None, "empty_input")]
    assert report.header == ()


def test_empty_header_row() -> None:
    report = validate_rows([[]], _schema())
    assert _codes(report) == [(1, None, "empty_header")]


def test_header_errors_stop_row_validation() -> None:
    text = "id,id,,extra\nnot-validated\n"
    report = validate_csv(text, _schema())
    assert _codes(report) == [
        (1, "id", "duplicate_column"),
        (1, None, "blank_column"),
        (1, "extra", "unexpected_column"),
        (1, "name", "missing_column"),
        (1, "score", "missing_column"),
    ]
    assert report.rows_checked == 0


def test_validate_header_directly() -> None:
    assert validate_header(["id", "name", "score"], _schema()) == []
    assert validate_header(["name"], _schema()) == [
        RowError(1, "id", "missing_column", "required column 'id' is missing"),
        RowError(1, "score", "missing_column", "required column 'score' is missing"),
    ]


# Invalid arguments


@pytest.mark.parametrize(
    ("kwargs", "exc"),
    [
        ({"name": ""}, ValueError),
        ({"name": " id"}, ValueError),
        ({"name": 3}, TypeError),
        ({"name": "a", "type": "date"}, ValueError),
        ({"name": "a", "required": 1}, TypeError),
        ({"name": "a", "nullable": None}, TypeError),
        ({"name": "a", "type": "str", "min_value": 1}, ValueError),
        ({"name": "a", "type": "int", "min_value": True}, TypeError),
        ({"name": "a", "type": "int", "max_value": "9"}, TypeError),
        ({"name": "a", "type": "float", "max_value": float("inf")}, ValueError),
        ({"name": "a", "type": "int", "min_value": 5, "max_value": 4}, ValueError),
    ],
)
def test_column_spec_rejects_invalid_arguments(kwargs: dict, exc: type[Exception]) -> None:
    with pytest.raises(exc):
        ColumnSpec(**kwargs)


def test_schema_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        Schema(())
    with pytest.raises(TypeError):
        Schema([ColumnSpec("a")])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Schema(("a",))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Schema((ColumnSpec("a"), ColumnSpec("a", "int")))
    with pytest.raises(TypeError):
        Schema((ColumnSpec("a"),), allow_extra_columns="yes")  # type: ignore[arg-type]


def test_validate_functions_reject_invalid_arguments() -> None:
    schema = _schema()
    with pytest.raises(TypeError):
        validate_csv(b"id\n", schema)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        validate_csv("id\n", "schema")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        validate_csv("id\n", schema, delimiter=",,")
    with pytest.raises(ValueError):
        validate_csv("id\n", schema, delimiter='"')
    with pytest.raises(TypeError):
        validate_rows("id,name", schema)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        validate_rows([["id", "name", "score"], ["1", 2, "3"]], schema)  # type: ignore[list-item]
    with pytest.raises(TypeError):
        validate_header("id", schema)  # type: ignore[arg-type]
