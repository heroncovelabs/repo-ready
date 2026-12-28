import dataclasses
import datetime as dt
import unittest

from repo_ready.d28c_csv_schema_043 import (
    ALLOWED_TYPES,
    ColumnSpec,
    CsvSchemaError,
    CsvValidationReport,
    RowError,
    Schema,
    coerce_value,
    validate_csv_text,
    validate_header,
    validate_rows,
)

INT = ColumnSpec("id", "int")
NAME = ColumnSpec("name", "str")
SCHEMA = Schema((INT, NAME))


def spec(type_: str = "str", nullable: bool = False) -> ColumnSpec:
    return ColumnSpec("c", type_, nullable=nullable)


class TestColumnSpec(unittest.TestCase):
    def test_defaults(self) -> None:
        col = ColumnSpec("a")
        self.assertEqual((col.type, col.required, col.nullable), ("str", True, False))

    def test_blank_name_rejected(self) -> None:
        with self.assertRaises(CsvSchemaError):
            ColumnSpec("   ")

    def test_empty_name_rejected(self) -> None:
        with self.assertRaises(CsvSchemaError):
            ColumnSpec("")

    def test_non_str_name_rejected(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec(1)  # type: ignore[arg-type]

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaises(CsvSchemaError):
            ColumnSpec("a", "decimal")

    def test_non_str_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec("a", ["int"])  # type: ignore[arg-type]

    def test_flags_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec("a", required=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ColumnSpec("a", nullable="yes")  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            INT.name = "x"  # type: ignore[misc]

    def test_allowed_types(self) -> None:
        self.assertEqual(ALLOWED_TYPES, {"str", "int", "float", "bool", "date"})


class TestSchema(unittest.TestCase):
    def test_empty_columns_rejected(self) -> None:
        with self.assertRaises(CsvSchemaError):
            Schema(())

    def test_list_columns_rejected(self) -> None:
        with self.assertRaises(CsvSchemaError):
            Schema([INT])  # type: ignore[arg-type]

    def test_non_spec_column_rejected(self) -> None:
        with self.assertRaises(CsvSchemaError):
            Schema((INT, "name"))  # type: ignore[arg-type]

    def test_duplicate_columns_rejected(self) -> None:
        with self.assertRaises(CsvSchemaError) as ctx:
            Schema((INT, ColumnSpec("id")))
        self.assertIn("id", str(ctx.exception))

    def test_allow_extra_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            Schema((INT,), allow_extra=0)  # type: ignore[arg-type]


class TestValidateHeader(unittest.TestCase):
    def test_happy_path_returns_tuple(self) -> None:
        self.assertEqual(validate_header(["id", "name"], SCHEMA), ("id", "name"))

    def test_order_may_differ_from_schema(self) -> None:
        self.assertEqual(validate_header(("name", "id"), SCHEMA), ("name", "id"))

    def test_missing_required_column(self) -> None:
        with self.assertRaises(CsvSchemaError) as ctx:
            validate_header(["id"], SCHEMA)
        self.assertIn("name", str(ctx.exception))

    def test_missing_optional_column_is_allowed(self) -> None:
        schema = Schema((INT, ColumnSpec("note", required=False)))
        self.assertEqual(validate_header(["id"], schema), ("id",))

    def test_unknown_column_rejected_by_default(self) -> None:
        with self.assertRaises(CsvSchemaError) as ctx:
            validate_header(["id", "name", "extra"], SCHEMA)
        self.assertIn("extra", str(ctx.exception))

    def test_unknown_column_allowed_with_allow_extra(self) -> None:
        schema = Schema((INT, NAME), allow_extra=True)
        self.assertEqual(validate_header(["id", "name", "extra"], schema), ("id", "name", "extra"))

    def test_duplicate_header_rejected(self) -> None:
        with self.assertRaises(CsvSchemaError) as ctx:
            validate_header(["id", "name", "id"], SCHEMA)
        self.assertIn("id", str(ctx.exception))

    def test_blank_header_name_rejected(self) -> None:
        with self.assertRaises(CsvSchemaError):
            validate_header(["id", "  "], SCHEMA)

    def test_empty_header_rejected(self) -> None:
        with self.assertRaises(CsvSchemaError):
            validate_header([], SCHEMA)

    def test_header_must_be_sequence_not_str(self) -> None:
        with self.assertRaises(TypeError):
            validate_header("id,name", SCHEMA)  # type: ignore[arg-type]

    def test_header_must_hold_only_str(self) -> None:
        with self.assertRaises(TypeError):
            validate_header(["id", ["name"]], SCHEMA)  # type: ignore[list-item]

    def test_header_must_hold_no_none(self) -> None:
        with self.assertRaises(TypeError):
            validate_header(["id", None], SCHEMA)  # type: ignore[list-item]

    def test_header_must_not_be_set(self) -> None:
        with self.assertRaises(TypeError):
            validate_header({"id", "name"}, SCHEMA)  # type: ignore[arg-type]

    def test_schema_must_be_schema(self) -> None:
        with self.assertRaises(TypeError):
            validate_header(["id"], [INT])  # type: ignore[arg-type]

    def test_case_sensitive_matching(self) -> None:
        with self.assertRaises(CsvSchemaError):
            validate_header(["ID", "name"], SCHEMA)


class TestCoerceValue(unittest.TestCase):
    def test_str_is_stripped(self) -> None:
        self.assertEqual(coerce_value("  hi  ", spec()), "hi")

    def test_int_values(self) -> None:
        self.assertEqual(coerce_value(" 42 ", spec("int")), 42)
        self.assertEqual(coerce_value("-7", spec("int")), -7)
        self.assertEqual(coerce_value("+0", spec("int")), 0)

    def test_int_rejects_non_decimal_forms(self) -> None:
        for raw in ["1.5", "1_000", "0x10", "1e3", "abc", "--1", "1 2"]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                coerce_value(raw, spec("int"))

    def test_int_huge_value_is_exact(self) -> None:
        big = "9" * 400
        self.assertEqual(coerce_value(big, spec("int")), int(big))

    def test_float_values(self) -> None:
        self.assertEqual(coerce_value("1.5", spec("float")), 1.5)
        self.assertEqual(coerce_value("-.5", spec("float")), -0.5)
        self.assertEqual(coerce_value("3.", spec("float")), 3.0)
        self.assertEqual(coerce_value("1e3", spec("float")), 1000.0)

    def test_float_rejects_words_and_specials(self) -> None:
        for raw in ["nan", "inf", "-Infinity", "1,5", "abc", "1.2.3"]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                coerce_value(raw, spec("float"))

    def test_float_overflow_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            coerce_value("1e400", spec("float"))

    def test_float_huge_integer_text_is_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            coerce_value("9" * 400 + "e1", spec("float"))

    def test_bool_values(self) -> None:
        for raw in ["true", "TRUE", "Yes", "1", "y", "T"]:
            with self.subTest(raw=raw):
                self.assertIs(coerce_value(raw, spec("bool")), True)
        for raw in ["false", "No", "0", "N", "f"]:
            with self.subTest(raw=raw):
                self.assertIs(coerce_value(raw, spec("bool")), False)

    def test_bool_rejects_other_text(self) -> None:
        for raw in ["maybe", "2", "on", "tru"]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                coerce_value(raw, spec("bool"))

    def test_date_values(self) -> None:
        self.assertEqual(coerce_value("2024-02-29", spec("date")), dt.date(2024, 2, 29))

    def test_date_rejects_invalid(self) -> None:
        for raw in ["2024-02-30", "2024/01/01", "24-01-01", "2024-1-1", "20240101", "today"]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                coerce_value(raw, spec("date"))

    def test_empty_cell_rejected_when_not_nullable(self) -> None:
        for kind in ["str", "int", "float", "bool", "date"]:
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                coerce_value("   ", spec(kind))

    def test_empty_cell_is_none_when_nullable(self) -> None:
        for kind in ["str", "int", "float", "bool", "date"]:
            with self.subTest(kind=kind):
                self.assertIsNone(coerce_value("", spec(kind, nullable=True)))

    def test_raw_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            coerce_value(1, spec("int"))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            coerce_value(None, spec())  # type: ignore[arg-type]

    def test_spec_must_be_column_spec(self) -> None:
        with self.assertRaises(TypeError):
            coerce_value("x", "str")  # type: ignore[arg-type]


class TestValidateRows(unittest.TestCase):
    def test_happy_path(self) -> None:
        report = validate_rows(["id", "name"], [["1", "a"], ["2", "b"]], SCHEMA)
        self.assertIsInstance(report, CsvValidationReport)
        self.assertTrue(report.ok)
        self.assertEqual(report.rows, ({"id": 1, "name": "a"}, {"id": 2, "name": "b"}))
        self.assertEqual(report.errors, ())

    def test_empty_rows_iterable(self) -> None:
        report = validate_rows(["id", "name"], [], SCHEMA)
        self.assertEqual(report.rows, ())
        self.assertTrue(report.ok)

    def test_generator_rows_accepted(self) -> None:
        report = validate_rows(["id", "name"], (r for r in [["3", "c"]]), SCHEMA)
        self.assertEqual(report.rows, ({"id": 3, "name": "c"},))

    def test_rows_keyed_by_schema_name_not_header_order(self) -> None:
        report = validate_rows(["name", "id"], [["a", "1"]], SCHEMA)
        self.assertEqual(report.rows, ({"id": 1, "name": "a"},))

    def test_extra_column_is_ignored_with_allow_extra(self) -> None:
        schema = Schema((INT,), allow_extra=True)
        report = validate_rows(["id", "junk"], [["1", "zzz"]], schema)
        self.assertEqual(report.rows, ({"id": 1},))

    def test_optional_missing_column_absent_from_record(self) -> None:
        schema = Schema((INT, ColumnSpec("note", required=False)))
        report = validate_rows(["id"], [["1"]], schema)
        self.assertEqual(report.rows, ({"id": 1},))

    def test_bad_rows_dropped_and_errors_recorded_in_line_order(self) -> None:
        rows = [["x", "a"], ["2", "b"], ["3"], ["", ""]]
        report = validate_rows(["id", "name"], rows, SCHEMA)
        self.assertEqual(report.rows, ({"id": 2, "name": "b"},))
        self.assertEqual(
            [(e.line, e.column) for e in report.errors],
            [(2, "id"), (4, None), (5, "id"), (5, "name")],
        )

    def test_wrong_field_count_reported_with_no_column(self) -> None:
        report = validate_rows(["id", "name"], [["1"], ["1", "a", "z"]], SCHEMA)
        self.assertEqual(
            report.errors,
            (
                RowError(2, None, "expected 2 field(s), got 1"),
                RowError(3, None, "expected 2 field(s), got 3"),
            ),
        )

    def test_error_order_within_row_is_column_position(self) -> None:
        schema = Schema((ColumnSpec("b", "int"), ColumnSpec("a", "int")))
        report = validate_rows(["b", "a"], [["x", "y"]], schema)
        self.assertEqual([e.column for e in report.errors], ["b", "a"])

    def test_first_line_offsets_numbers(self) -> None:
        report = validate_rows(["id", "name"], [["x", "a"]], SCHEMA, first_line=10)
        self.assertEqual(report.errors[0].line, 10)

    def test_first_line_validation(self) -> None:
        with self.assertRaises(TypeError):
            validate_rows(["id", "name"], [], SCHEMA, first_line=2.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_rows(["id", "name"], [], SCHEMA, first_line=True)  # type: ignore[arg-type]
        with self.assertRaises(CsvSchemaError):
            validate_rows(["id", "name"], [], SCHEMA, first_line=0)

    def test_rows_must_be_iterable_not_str(self) -> None:
        with self.assertRaises(TypeError):
            validate_rows(["id", "name"], "1,a", SCHEMA)  # type: ignore[arg-type]

    def test_rows_must_not_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            validate_rows(["id", "name"], {"1": "a"}, SCHEMA)  # type: ignore[arg-type]

    def test_rows_must_not_be_none(self) -> None:
        with self.assertRaises(TypeError):
            validate_rows(["id", "name"], None, SCHEMA)  # type: ignore[arg-type]

    def test_row_must_be_sequence_of_str(self) -> None:
        with self.assertRaises(TypeError):
            validate_rows(["id", "name"], ["1,a"], SCHEMA)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            validate_rows(["id", "name"], [["1", 2]], SCHEMA)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            validate_rows(["id", "name"], [["1", ["a"]]], SCHEMA)  # type: ignore[list-item]

    def test_row_set_rejected(self) -> None:
        with self.assertRaises(TypeError):
            validate_rows(["id", "name"], [{"1", "a"}], SCHEMA)  # type: ignore[list-item]

    def test_header_error_raised_before_rows(self) -> None:
        with self.assertRaises(CsvSchemaError):
            validate_rows(["id"], [[1]], SCHEMA)  # type: ignore[list-item]

    def test_report_is_frozen(self) -> None:
        report = validate_rows(["id", "name"], [], SCHEMA)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.rows = ()  # type: ignore[misc]


class TestValidateCsvText(unittest.TestCase):
    def test_happy_path(self) -> None:
        report = validate_csv_text("id,name\n1,a\n2,b\n", SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(len(report.rows), 2)

    def test_header_only_is_empty_report(self) -> None:
        report = validate_csv_text("id,name\n", SCHEMA)
        self.assertEqual(report.rows, ())
        self.assertEqual(report.errors, ())

    def test_no_header_rejected(self) -> None:
        with self.assertRaises(CsvSchemaError):
            validate_csv_text("", SCHEMA)
        with self.assertRaises(CsvSchemaError):
            validate_csv_text("\n\n", SCHEMA)

    def test_text_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            validate_csv_text(b"id,name\n", SCHEMA)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_csv_text(None, SCHEMA)  # type: ignore[arg-type]

    def test_blank_lines_skipped_and_line_numbers_are_physical(self) -> None:
        text = "id,name\n1,a\n\n\nx,b\n"
        report = validate_csv_text(text, SCHEMA)
        self.assertEqual(report.rows, ({"id": 1, "name": "a"},))
        self.assertEqual(report.errors, (RowError(5, "id", "not an integer: 'x'"),))

    def test_quoted_field_with_comma_and_newline(self) -> None:
        schema = Schema((ColumnSpec("note"), INT))
        report = validate_csv_text('note,id\n"a,b\nc",1\n', schema)
        self.assertEqual(report.rows, ({"note": "a,b\nc", "id": 1},))

    def test_malformed_csv_rejected(self) -> None:
        with self.assertRaises(CsvSchemaError):
            validate_csv_text('id,name\n1,"unterminated\n', SCHEMA)

    def test_header_problems_raise(self) -> None:
        with self.assertRaises(CsvSchemaError):
            validate_csv_text("id\n1\n", SCHEMA)
        with self.assertRaises(CsvSchemaError):
            validate_csv_text("id,name,id\n1,a,2\n", SCHEMA)

    def test_crlf_line_endings(self) -> None:
        report = validate_csv_text("id,name\r\n1,a\r\nq,b\r\n", SCHEMA)
        self.assertEqual(report.rows, ({"id": 1, "name": "a"},))
        self.assertEqual(report.errors[0].line, 3)

    def test_schema_must_be_schema(self) -> None:
        with self.assertRaises(TypeError):
            validate_csv_text("id,name\n", object())  # type: ignore[arg-type]

    def test_whitespace_only_cells_in_all_blank_record_are_errors(self) -> None:
        report = validate_csv_text("id,name\n,\n", SCHEMA)
        self.assertEqual(report.rows, ())
        self.assertEqual([e.column for e in report.errors], ["id", "name"])

    def test_output_is_deterministic(self) -> None:
        text = "id,name\nz,1\n2,\n3,c\n"
        self.assertEqual(validate_csv_text(text, SCHEMA), validate_csv_text(text, SCHEMA))


class TestRowErrorAndReport(unittest.TestCase):
    def test_row_error_fields(self) -> None:
        err = RowError(3, "id", "msg")
        self.assertEqual((err.line, err.column, err.message), (3, "id", "msg"))

    def test_report_ok_false_when_errors(self) -> None:
        report = validate_rows(["id", "name"], [["x", "a"]], SCHEMA)
        self.assertFalse(report.ok)


if __name__ == "__main__":
    unittest.main()
