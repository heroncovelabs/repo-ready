import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_csv_schema_123 import (
    ColumnSpec,
    CsvSchema,
    RowError,
    coerce_value,
    validate_csv,
    validate_header,
)

SCHEMA = CsvSchema(
    (
        ColumnSpec("id", "int"),
        ColumnSpec("name"),
        ColumnSpec("score", "float", required=False, nullable=True),
        ColumnSpec("active", "bool", required=False),
    )
)


def codes(errors: tuple[RowError, ...] | list[RowError]) -> list[tuple[int, str | None, str]]:
    return [(e.line, e.column, e.code) for e in errors]


class TestCoerceValue(unittest.TestCase):
    def test_str_is_unchanged(self) -> None:
        self.assertEqual(coerce_value("  a b ", "str"), "  a b ")

    def test_int(self) -> None:
        self.assertEqual(coerce_value(" 42 ", "int"), 42)
        self.assertEqual(coerce_value("-0", "int"), 0)
        self.assertEqual(coerce_value("+7", "int"), 7)
        self.assertEqual(coerce_value("9" * 30, "int"), int("9" * 30))

    def test_int_rejects_non_integers(self) -> None:
        for raw in ("1.0", "1_000", "abc", "", "1e3", "0x10"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                coerce_value(raw, "int")

    def test_float(self) -> None:
        self.assertEqual(coerce_value("1.5", "float"), 1.5)
        self.assertEqual(coerce_value(".5", "float"), 0.5)
        self.assertEqual(coerce_value("3", "float"), 3.0)
        self.assertEqual(coerce_value("-2e3", "float"), -2000.0)

    def test_float_rejects_non_finite_and_garbage(self) -> None:
        for raw in ("nan", "inf", "-Infinity", "1e999", "1_0", "1.2.3", "."):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                coerce_value(raw, "float")

    def test_bool(self) -> None:
        for raw in ("true", "YES", " 1 "):
            self.assertIs(coerce_value(raw, "bool"), True)
        for raw in ("False", "no", "0"):
            self.assertIs(coerce_value(raw, "bool"), False)
        with self.assertRaises(ValueError):
            coerce_value("maybe", "bool")

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            coerce_value(1, "int")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            coerce_value("1", "date")


class TestSchemaValidation(unittest.TestCase):
    def test_column_spec_rejects_bad_values(self) -> None:
        with self.assertRaises(ValueError):
            ColumnSpec("")
        with self.assertRaises(ValueError):
            ColumnSpec("   ")
        with self.assertRaises(ValueError):
            ColumnSpec("x", "decimal")
        with self.assertRaises(TypeError):
            ColumnSpec("x", required="yes")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ColumnSpec("x", nullable=1)  # type: ignore[arg-type]

    def test_schema_rejects_bad_columns(self) -> None:
        with self.assertRaises(ValueError):
            CsvSchema(())
        with self.assertRaises(ValueError):
            CsvSchema([ColumnSpec("a")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CsvSchema(("a",))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CsvSchema((ColumnSpec("a"), ColumnSpec("a", "int")))
        with self.assertRaises(TypeError):
            CsvSchema((ColumnSpec("a"),), allow_extra_columns=None)  # type: ignore[arg-type]

    def test_dataclasses_are_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            SCHEMA.allow_extra_columns = False  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            RowError(1, None, "x", "y").line = 2  # type: ignore[misc]


class TestValidateHeader(unittest.TestCase):
    def test_valid_header(self) -> None:
        self.assertEqual(validate_header(["name", "id", "score"], SCHEMA), [])

    def test_reports_problems_in_header_order(self) -> None:
        strict = CsvSchema((ColumnSpec("id", "int"), ColumnSpec("name")), allow_extra_columns=False)
        errors = validate_header(["extra", "", "id", "id"], strict)
        self.assertEqual(
            codes(errors),
            [
                (1, "extra", "unexpected_column"),
                (1, None, "blank_header"),
                (1, "id", "duplicate_column"),
                (1, "name", "missing_column"),
            ],
        )
        self.assertEqual(errors[1].message, "header field 2 is blank")

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            validate_header(["id"], object())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_header(["id", 3], SCHEMA)  # type: ignore[list-item]


class TestValidateCsv(unittest.TestCase):
    def test_happy_path(self) -> None:
        text = "id,name,score,active\r\n1,Ada,9.5,yes\r\n2,Bob,,no\r\n"
        report = validate_csv(text, SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.header, ("id", "name", "score", "active"))
        self.assertEqual(
            report.records,
            (
                {"id": 1, "name": "Ada", "score": 9.5, "active": True},
                {"id": 2, "name": "Bob", "score": None, "active": False},
            ),
        )

    def test_optional_column_absent_and_extra_kept(self) -> None:
        report = validate_csv("name,id,note\nAda,1,hi\n", SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(
            report.records,
            ({"name": "Ada", "id": 1, "note": "hi", "score": None, "active": None},),
        )

    def test_quoted_fields_and_blank_lines(self) -> None:
        text = 'id,name\n\n1,"Smith, Jane"\n\n2,"multi\nline"\n'
        report = validate_csv(text, SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual([r["name"] for r in report.records], ["Smith, Jane", "multi\nline"])

    def test_header_only(self) -> None:
        report = validate_csv("id,name\n", SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.records, ())

    def test_empty_input(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            with self.subTest(text=text):
                report = validate_csv(text, SCHEMA)
                self.assertFalse(report.ok)
                self.assertEqual(report.header, ())
                self.assertEqual(codes(report.errors), [(0, None, "empty_input")])

    def test_header_errors_stop_row_validation(self) -> None:
        report = validate_csv("id,id\nx,y\n", SCHEMA)
        self.assertEqual(
            codes(report.errors),
            [(1, "id", "duplicate_column"), (1, "name", "missing_column")],
        )
        self.assertEqual(report.records, ())

    def test_row_errors_are_sorted_and_rows_excluded(self) -> None:
        text = "active,name,id,score\nmaybe,,x,abc\nyes,Ada,1,2\n1,Bob\n0,Cy,3,4,5\n"
        report = validate_csv(text, SCHEMA)
        self.assertEqual(
            codes(report.errors),
            [
                (2, "active", "invalid_bool"),
                (2, "name", "empty_value"),
                (2, "id", "invalid_int"),
                (2, "score", "invalid_float"),
                (4, None, "field_count"),
                (5, None, "field_count"),
            ],
        )
        self.assertEqual(report.errors[4].message, "expected 4 fields, got 2")
        self.assertEqual(
            report.records, ({"active": True, "name": "Ada", "id": 1, "score": 2.0},)
        )

    def test_whitespace_only_cells(self) -> None:
        report = validate_csv("id,name,score\n  ,  , \n", SCHEMA)
        # Whitespace is a value for str columns but blank for typed ones.
        self.assertEqual(codes(report.errors), [(2, "id", "empty_value")])

    def test_line_numbers_track_physical_lines(self) -> None:
        text = 'id,name\n1,"a\nb"\n\nx,c\n'
        report = validate_csv(text, SCHEMA)
        self.assertEqual(codes(report.errors), [(5, "id", "invalid_int")])

    def test_malformed_csv(self) -> None:
        report = validate_csv('id,name\n1,"unterminated\n', SCHEMA)
        self.assertEqual([e.code for e in report.errors], ["malformed_csv"])
        self.assertEqual(report.records, ())

    def test_output_is_deterministic(self) -> None:
        text = "id,name,score\nx,,y\n1,,\n"
        self.assertEqual(validate_csv(text, SCHEMA), validate_csv(text, SCHEMA))

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            validate_csv(b"id,name\n", SCHEMA)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_csv("id,name\n", {"id": "int"})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
