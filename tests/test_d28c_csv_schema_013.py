import dataclasses

import pytest

from repo_ready.d28c_csv_schema_013 import (
    SUPPORTED_TYPES,
    ColumnSpec,
    CsvSchema,
    CsvValidationReport,
    RowError,
    coerce_value,
    validate_csv_text,
    validate_header,
)


def make_schema() -> CsvSchema:
    return CsvSchema(
        (
            ColumnSpec("id", "int"),
            ColumnSpec("name", "str"),
            ColumnSpec("score", "float", required=False),
            ColumnSpec("active", "bool"),
        )
    )


SCHEMA = make_schema()
HEADER = "id,name,score,active\n"


def test_happy_path_coerces_and_orders_rows():
    report = validate_csv_text(
        HEADER + "1, Ada ,2.5,yes\n2,Bob,,no\n", SCHEMA
    )
    assert report.header == ("id", "name", "score", "active")
    assert report.header_errors == ()
    assert report.row_errors == ()
    assert report.ok
    assert report.rows == (
        {"id": 1, "name": "Ada", "score": 2.5, "active": True},
        {"id": 2, "name": "Bob", "score": None, "active": False},
    )


def test_report_is_frozen():
    report = validate_csv_text(HEADER, SCHEMA)
    assert isinstance(report, CsvValidationReport)
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.header = ("x",)  # type: ignore[misc]


def test_quoted_cells_keep_commas():
    report = validate_csv_text(HEADER + '1,"Smith, J",,true\n', SCHEMA)
    assert report.rows == ({"id": 1, "name": "Smith, J", "score": None, "active": True},)


def test_blank_lines_are_skipped():
    report = validate_csv_text("\n\n" + HEADER + "\n1,Ada,,true\n\n", SCHEMA)
    assert report.ok
    assert len(report.rows) == 1


def test_all_empty_cell_row_is_validated_not_skipped():
    report = validate_csv_text(HEADER + ",,,\n", SCHEMA)
    assert report.rows == ()
    assert report.row_errors == (
        RowError(1, "id", "value is required"),
        RowError(1, "name", "value is required"),
        RowError(1, "active", "value is required"),
    )


def test_whitespace_only_required_cell_is_required_error():
    report = validate_csv_text(HEADER + "1,   ,,true\n", SCHEMA)
    assert report.row_errors == (RowError(1, "name", "value is required"),)


def test_error_row_does_not_disturb_following_rows():
    report = validate_csv_text(HEADER + "x,A,,true\n2,B,,false\nbad\n3,C,1.5,1\n", SCHEMA)
    assert report.rows == (
        {"id": 2, "name": "B", "score": None, "active": False},
        {"id": 3, "name": "C", "score": 1.5, "active": True},
    )
    assert report.row_errors == (
        RowError(1, "id", "expected int, found 'x'"),
        RowError(3, "", "expected 4 fields, found 1"),
    )


def test_last_row_error_is_reported_with_its_number():
    report = validate_csv_text(HEADER + "1,A,,true\n2,B,,true\n3,C,,maybe\n", SCHEMA)
    assert len(report.rows) == 2
    assert report.row_errors == (RowError(3, "active", "expected bool, found 'maybe'"),)


def test_optional_column_absent_from_header_is_none():
    schema = CsvSchema((ColumnSpec("id", "int"), ColumnSpec("note", "str", required=False)))
    report = validate_csv_text("id\n5\n", schema)
    assert report.ok
    assert report.rows == ({"id": 5, "note": None},)


def test_leading_zeros_and_signed_zero_coerce():
    assert coerce_value("007", "int") == 7
    assert coerce_value("-0.0", "float") == 0.0
    schema = CsvSchema((ColumnSpec("n", "int"),))
    assert validate_csv_text("n\n007\n", schema).rows == ({"n": 7},)


def test_empty_header_only_schema_with_optional_columns():
    schema = CsvSchema((ColumnSpec("a", "int", required=False),))
    report = validate_csv_text("\n\n", schema)
    assert report.header_errors == ("header row is missing",)
    assert validate_csv_text("b,c\n1,2\n", schema).rows == ({"a": None},)


def test_header_only_and_empty_text():
    assert validate_csv_text(HEADER, SCHEMA).rows == ()
    assert validate_csv_text(HEADER, SCHEMA).ok
    empty = validate_csv_text("", SCHEMA)
    assert empty == CsvValidationReport((), ("header row is missing",), (), ())
    assert not empty.ok
    assert validate_csv_text("\n\n  \n", SCHEMA).header_errors == ("header row is missing",)


def test_missing_required_column_is_header_error_and_skips_rows():
    report = validate_csv_text("id,name\n1,Ada\n", SCHEMA)
    assert report.header_errors == ("missing required column: active",)
    assert report.rows == ()
    assert report.row_errors == ()
    assert not report.ok


def test_header_cells_are_stripped_and_extra_columns_ignored():
    report = validate_csv_text(" id , name ,extra,score,active\n1,Ada,zz,,1\n", SCHEMA)
    assert report.header == ("id", "name", "extra", "score", "active")
    assert report.ok
    assert report.rows == ({"id": 1, "name": "Ada", "score": None, "active": True},)


def test_duplicate_and_empty_header_names():
    dup = validate_csv_text("id,id,name,score,active\n", SCHEMA)
    assert dup.header_errors == ("duplicate column: id",)
    empty = validate_csv_text("id,,name,score,active\n", SCHEMA)
    assert empty.header_errors == ("empty column name at position 1",)
    both = validate_csv_text("id,,name\n", SCHEMA)
    assert both.header_errors == (
        "empty column name at position 1",
        "missing required column: active",
    )


def test_row_errors_are_ordered_by_row_then_column():
    text = HEADER + "x,,abc,maybe\n1,Ada,1e3,TRUE\n"
    report = validate_csv_text(text, SCHEMA)
    assert report.row_errors == (
        RowError(1, "id", "expected int, found 'x'"),
        RowError(1, "name", "value is required"),
        RowError(1, "score", "expected float, found 'abc'"),
        RowError(1, "active", "expected bool, found 'maybe'"),
    )
    assert report.rows == ({"id": 1, "name": "Ada", "score": 1000.0, "active": True},)
    assert not report.ok


def test_field_count_mismatch_is_record_error():
    report = validate_csv_text(HEADER + "1,Ada\n1,Ada,,true,extra\n", SCHEMA)
    assert report.row_errors == (
        RowError(1, "", "expected 4 fields, found 2"),
        RowError(2, "", "expected 4 fields, found 5"),
    )
    assert report.rows == ()


def test_row_numbers_count_data_rows_only():
    report = validate_csv_text(HEADER + "1,A,,true\nbad,B,,true\n", SCHEMA)
    assert [error.row_number for error in report.row_errors] == [2]


def test_validate_header_direct():
    assert validate_header(("id", "name", "score", "active"), SCHEMA) == ()
    assert validate_header([" id", "name ", "active"], SCHEMA) == ()
    assert validate_header(("name",), SCHEMA) == (
        "missing required column: id",
        "missing required column: active",
    )
    with pytest.raises(TypeError):
        validate_header("id,name", SCHEMA)
    with pytest.raises(TypeError):
        validate_header(("id", 3), SCHEMA)
    with pytest.raises(TypeError):
        validate_header(("id",), ("id",))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("raw", "type_name", "expected"),
    [
        ("abc", "str", "abc"),
        ("42", "int", 42),
        ("+7", "int", 7),
        ("-0", "int", 0),
        ("2.5", "float", 2.5),
        ("1.", "float", 1.0),
        (".5", "float", 0.5),
        ("-1e3", "float", -1000.0),
        ("YES", "bool", True),
        ("true", "bool", True),
        ("1", "bool", True),
        ("No", "bool", False),
        ("0", "bool", False),
    ],
)
def test_coerce_value_accepts(raw, type_name, expected):
    value = coerce_value(raw, type_name)
    assert value == expected
    assert type(value) is type(expected)


@pytest.mark.parametrize(
    ("raw", "type_name"),
    [
        ("1.0", "int"),
        ("1_000", "int"),
        ("", "int"),
        ("nan", "float"),
        ("inf", "float"),
        ("1e400", "float"),
        ("abc", "float"),
        ("2", "bool"),
        ("maybe", "bool"),
    ],
)
def test_coerce_value_rejects(raw, type_name):
    with pytest.raises(ValueError):
        coerce_value(raw, type_name)


def test_coerce_value_argument_errors():
    with pytest.raises(TypeError):
        coerce_value(1, "int")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        coerce_value("1", None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        coerce_value("1", "decimal")
    assert SUPPORTED_TYPES == frozenset({"str", "int", "float", "bool"})


def test_column_spec_defaults_and_validation():
    spec = ColumnSpec("id")
    assert (spec.type, spec.required) == ("str", True)
    with pytest.raises(ValueError):
        ColumnSpec("")
    with pytest.raises(ValueError):
        ColumnSpec(" id")
    with pytest.raises(ValueError):
        ColumnSpec("id", "date")
    with pytest.raises(TypeError):
        ColumnSpec(3)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ColumnSpec("id", 3)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ColumnSpec("id", "int", "yes")  # type: ignore[arg-type]


def test_csv_schema_validation():
    assert CsvSchema([ColumnSpec("a")]).columns == (ColumnSpec("a"),)
    with pytest.raises(ValueError):
        CsvSchema(())
    with pytest.raises(ValueError):
        CsvSchema((ColumnSpec("id"), ColumnSpec("id", "int")))
    with pytest.raises(TypeError):
        CsvSchema((ColumnSpec("id"), "name"))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        CsvSchema("id")  # type: ignore[arg-type]


def test_validate_csv_text_argument_errors():
    with pytest.raises(TypeError):
        validate_csv_text(b"id\n", SCHEMA)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        validate_csv_text(HEADER, ["id"])  # type: ignore[arg-type]
