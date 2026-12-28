import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_csv_schema_103 import (
    ColumnSpec,
    CsvSchema,
    RowError,
    ValidationReport,
    coerce_value,
    format_report,
    validate_csv,
    validate_header,
)

SCHEMA = CsvSchema(
    columns=(
        ColumnSpec("id", "int"),
        ColumnSpec("name"),
        ColumnSpec("score", "float", required=False),
        ColumnSpec("active", "bool", required=False),
    )
)


class TestColumnSpecAndSchema(unittest.TestCase):
    def test_defaults(self) -> None:
        spec = ColumnSpec("name")
        self.assertEqual((spec.type, spec.required), ("str", True))

    def test_invalid_column_spec(self) -> None:
        for kwargs in (
            {"name": ""},
            {"name": "  "},
            {"name": " id"},
            {"name": 3},
            {"name": "id", "type": "date"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ColumnSpec(**kwargs)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ColumnSpec("id", required="yes")  # type: ignore[arg-type]

    def test_invalid_schema(self) -> None:
        with self.assertRaises(ValueError):
            CsvSchema(columns=())
        with self.assertRaises(ValueError):
            CsvSchema(columns=(ColumnSpec("id"), ColumnSpec("id", "int")))
        with self.assertRaises(TypeError):
            CsvSchema(columns=[ColumnSpec("id")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CsvSchema(columns=("id",))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CsvSchema(columns=(ColumnSpec("id"),), allow_extra=1)  # type: ignore[arg-type]

    def test_dataclasses_are_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            SCHEMA.allow_extra = True  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            RowError(1, "", "x", "y").row = 2  # type: ignore[misc]


class TestCoerceValue(unittest.TestCase):
    def test_happy_paths(self) -> None:
        self.assertEqual(coerce_value(" a b ", "str"), " a b ")
        self.assertEqual(coerce_value(" 42 ", "int"), 42)
        self.assertEqual(coerce_value("-0", "int"), 0)
        self.assertEqual(coerce_value("+7", "int"), 7)
        self.assertEqual(coerce_value("99999999999999999999", "int"), 99999999999999999999)
        self.assertEqual(coerce_value("1e3", "float"), 1000.0)
        self.assertEqual(coerce_value("-0.5", "float"), -0.5)
        for raw in ("true", "YES", "1"):
            self.assertIs(coerce_value(raw, "bool"), True)
        for raw in ("False", "no", "0"):
            self.assertIs(coerce_value(raw, "bool"), False)

    def test_rejects_bad_values(self) -> None:
        for raw, column_type in (
            ("1.0", "int"),
            ("1_000", "int"),
            ("", "int"),
            ("abc", "float"),
            ("nan", "float"),
            ("inf", "float"),
            ("-Infinity", "float"),
            ("maybe", "bool"),
            ("2", "bool"),
            ("x", "date"),
        ):
            with self.subTest(raw=raw, column_type=column_type), self.assertRaises(ValueError):
                coerce_value(raw, column_type)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            coerce_value(1, "int")  # type: ignore[arg-type]


class TestValidateHeader(unittest.TestCase):
    def test_valid_header(self) -> None:
        self.assertEqual(validate_header(["id", "name"], SCHEMA), ())
        self.assertEqual(validate_header([" id ", "name", "active"], SCHEMA), ())

    def test_reports_problems_in_deterministic_order(self) -> None:
        errors = validate_header(["name", "", "extra", "name", "zzz", "extra"], SCHEMA)
        self.assertEqual(
            [(e.row, e.column, e.code) for e in errors],
            [
                (1, "", "blank_column"),
                (1, "name", "duplicate_column"),
                (1, "extra", "duplicate_column"),
                (1, "id", "missing_column"),
                (1, "extra", "unexpected_column"),
                (1, "zzz", "unexpected_column"),
            ],
        )

    def test_allow_extra(self) -> None:
        schema = CsvSchema(columns=(ColumnSpec("id"),), allow_extra=True)
        self.assertEqual(validate_header(["id", "other"], schema), ())

    def test_empty_header(self) -> None:
        (error,) = validate_header([], SCHEMA)
        self.assertEqual((error.row, error.code), (1, "empty_header"))

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            validate_header("id,name", SCHEMA)
        with self.assertRaises(TypeError):
            validate_header(["id", 2], SCHEMA)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            validate_header(["id"], "schema")  # type: ignore[arg-type]


class TestValidateCsv(unittest.TestCase):
    def test_happy_path(self) -> None:
        text = "id,name,score,active\r\n1,Ada,9.5,yes\r\n2,Bob,,\r\n"
        report = validate_csv(text, SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.header, ("id", "name", "score", "active"))
        self.assertEqual(
            report.rows,
            (
                {"id": 1, "name": "Ada", "score": 9.5, "active": True},
                {"id": 2, "name": "Bob", "score": None, "active": None},
            ),
        )

    def test_header_order_and_optional_absent_columns(self) -> None:
        report = validate_csv("name,id\nAda,1\n", SCHEMA)
        self.assertEqual(report.rows, ({"id": 1, "name": "Ada", "score": None, "active": None},))

    def test_quoted_fields_bom_and_no_trailing_newline(self) -> None:
        text = '\N{BYTE ORDER MARK}id,name\n1,"Lovelace, Ada"\n2,"multi\nline"'
        report = validate_csv(text, SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual([row["name"] for row in report.rows], ["Lovelace, Ada", "multi\nline"])

    def test_extra_columns_are_ignored_when_allowed(self) -> None:
        schema = CsvSchema(columns=(ColumnSpec("id", "int"),), allow_extra=True)
        report = validate_csv("id,note\n5,hi\n", schema)
        self.assertEqual(report.rows, ({"id": 5},))

    def test_header_only(self) -> None:
        report = validate_csv("id,name\n", SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.rows, ())

    def test_empty_input(self) -> None:
        for text in ("", "\n"):
            with self.subTest(text=text):
                report = validate_csv(text, SCHEMA)
                self.assertFalse(report.ok)
                self.assertEqual(report.header, ())
                self.assertEqual([(e.row, e.code) for e in report.errors], [(1, "empty_header")])

    def test_header_errors_stop_row_validation(self) -> None:
        report = validate_csv("name,bogus\nAda,x\n", SCHEMA)
        self.assertEqual(report.rows, ())
        self.assertEqual(
            [(e.column, e.code) for e in report.errors],
            [("id", "missing_column"), ("bogus", "unexpected_column")],
        )

    def test_row_errors_are_ordered_by_row_then_schema_column(self) -> None:
        text = "active,score,name,id\nmaybe,x,,1.5\n,,Ok,3\nno,inf,Zed,\n"
        report = validate_csv(text, SCHEMA)
        self.assertEqual(
            [(e.row, e.column, e.code) for e in report.errors],
            [
                (2, "id", "invalid_int"),
                (2, "name", "missing_value"),
                (2, "score", "invalid_float"),
                (2, "active", "invalid_bool"),
                (4, "id", "missing_value"),
                (4, "score", "invalid_float"),
            ],
        )
        self.assertEqual(report.rows, ({"id": 3, "name": "Ok", "score": None, "active": None},))

    def test_field_count_and_blank_lines(self) -> None:
        text = "id,name\n1,Ada\n\n2\n3,Bob,extra\n4,Cy\n"
        report = validate_csv(text, SCHEMA)
        self.assertEqual(
            report.errors,
            (
                RowError(4, "", "field_count", "expected 2 fields, found 1"),
                RowError(5, "", "field_count", "expected 2 fields, found 3"),
            ),
        )
        self.assertEqual([row["id"] for row in report.rows], [1, 4])

    def test_malformed_quoting_stops_parsing(self) -> None:
        report = validate_csv('id,name\n1,Ada\n2,"Bob"x\n3,Cy\n', SCHEMA)
        self.assertEqual([row["id"] for row in report.rows], [1])
        (error,) = report.errors
        self.assertEqual((error.row, error.column, error.code), (3, "", "malformed"))

    def test_malformed_header(self) -> None:
        report = validate_csv('"id"x,name\n', SCHEMA)
        self.assertEqual([(e.row, e.code) for e in report.errors], [(1, "malformed")])

    def test_deterministic(self) -> None:
        text = "id,name\nx,\n2,B\n"
        self.assertEqual(validate_csv(text, SCHEMA), validate_csv(text, SCHEMA))

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            validate_csv(b"id\n1\n", SCHEMA)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_csv("id\n1\n", None)  # type: ignore[arg-type]


class TestFormatReport(unittest.TestCase):
    def test_ok_report(self) -> None:
        report = validate_csv("id,name\n1,Ada\n", SCHEMA)
        self.assertEqual(format_report(report), "OK: 1 row(s) valid\n")

    def test_error_report(self) -> None:
        report = validate_csv("id,name\nx,Ada\n1\n", SCHEMA)
        self.assertEqual(
            format_report(report),
            "2 error(s):\n"
            "row 2 [id] invalid_int: 'x' is not an integer\n"
            "row 3 field_count: expected 2 fields, found 1\n",
        )

    def test_rejects_non_report(self) -> None:
        with self.assertRaises(TypeError):
            format_report(ValidationReport)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
