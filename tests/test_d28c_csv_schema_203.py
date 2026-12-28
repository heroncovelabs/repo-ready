import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_csv_schema_203 import (
    ColumnSpec,
    CsvSchema,
    RowError,
    ValidationReport,
    format_errors,
    validate_csv,
)

BOM = chr(0xFEFF)

SCHEMA = CsvSchema(
    (
        ColumnSpec("id", "int"),
        ColumnSpec("name"),
        ColumnSpec("score", "float", required=False),
        ColumnSpec("active", "bool", required=False),
    )
)


def codes(report: ValidationReport) -> list[tuple[int, str | None, str]]:
    return [(e.line, e.column, e.code) for e in report.errors]


class TestHappyPath(unittest.TestCase):
    def test_coerces_typed_values(self) -> None:
        text = "id,name,score,active\n1,Ada,9.5,yes\n-2,Bob,,FALSE\n"
        report = validate_csv(text, SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.header, ("id", "name", "score", "active"))
        self.assertEqual(
            report.rows,
            (
                {"id": 1, "name": "Ada", "score": 9.5, "active": True},
                {"id": -2, "name": "Bob", "score": None, "active": False},
            ),
        )

    def test_header_order_and_optional_columns_may_be_absent(self) -> None:
        report = validate_csv("name,id\nAda,+7\n", SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.rows, ({"name": "Ada", "id": 7, "score": None, "active": None},))

    def test_header_only_yields_no_rows(self) -> None:
        report = validate_csv("id,name", SCHEMA)
        self.assertEqual(report, ValidationReport(("id", "name"), (), ()))

    def test_bom_header_whitespace_crlf_and_blank_lines(self) -> None:
        text = BOM + " id , name \r\n\r\n 3 ,Cy\r\n"
        report = validate_csv(text, SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.rows[0]["id"], 3)

    def test_string_values_keep_whitespace_and_quoting(self) -> None:
        report = validate_csv('id,name\n1," a, ""b"" "\n', SCHEMA)
        self.assertEqual(report.rows[0]["name"], ' a, "b" ')

    def test_float_forms_and_bool_digits(self) -> None:
        text = "id,name,score,active\n1,a,.5,1\n2,b,1e3,0\n3,c,-2.,True\n"
        report = validate_csv(text, SCHEMA)
        self.assertEqual([r["score"] for r in report.rows], [0.5, 1000.0, -2.0])
        self.assertEqual([r["active"] for r in report.rows], [True, False, True])

    def test_custom_delimiter_and_allow_extra(self) -> None:
        schema = CsvSchema((ColumnSpec("id", "int"),), allow_extra=True)
        report = validate_csv("id;note\n5;x\n", schema, delimiter=";")
        self.assertTrue(report.ok)
        self.assertEqual(report.rows, ({"id": 5},))


class TestHeaderErrors(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", BOM):
            with self.subTest(text=text):
                report = validate_csv(text, SCHEMA)
                self.assertEqual(codes(report), [(1, None, "empty_input")])
                self.assertEqual(report.header, ())

    def test_header_problems_are_ordered_and_rows_skipped(self) -> None:
        report = validate_csv("name,,name,extra\nA,,B,C\n", SCHEMA)
        self.assertEqual(
            codes(report),
            [
                (1, None, "blank_column"),
                (1, "name", "duplicate_column"),
                (1, "id", "missing_column"),
                (1, "extra", "unexpected_column"),
            ],
        )
        self.assertEqual(report.rows, ())

    def test_header_line_after_leading_blank_lines(self) -> None:
        report = validate_csv("\n\nname\n", SCHEMA)
        self.assertEqual(codes(report), [(3, "id", "missing_column")])


class TestRowErrors(unittest.TestCase):
    def test_row_errors_are_deterministic(self) -> None:
        text = (
            "id,name,score,active\n"
            "x,,nan,maybe\n"
            "1,ok\n"
            "2,ok,1.0,true,extra\n"
            "1_000,ok,inf,\n"
            "4,ok,1e999,no\n"
        )
        report = validate_csv(text, SCHEMA)
        self.assertEqual(
            codes(report),
            [
                (2, "id", "invalid_type"),
                (2, "name", "missing_value"),
                (2, "score", "invalid_type"),
                (2, "active", "invalid_type"),
                (3, None, "field_count"),
                (4, None, "field_count"),
                (5, "id", "invalid_type"),
                (5, "score", "invalid_type"),
                (6, "score", "invalid_type"),
            ],
        )
        self.assertEqual(report.rows, ())
        self.assertEqual(report, validate_csv(text, SCHEMA))

    def test_valid_rows_kept_alongside_invalid_ones(self) -> None:
        report = validate_csv("id,name\n1,a\nb,b\n3,c\n", SCHEMA)
        self.assertEqual([r["id"] for r in report.rows], [1, 3])
        self.assertEqual(codes(report), [(3, "id", "invalid_type")])

    def test_non_ascii_digits_rejected(self) -> None:
        report = validate_csv("id,name\n٣,a\n", SCHEMA)
        self.assertEqual(codes(report), [(2, "id", "invalid_type")])

    def test_lines_account_for_multiline_fields(self) -> None:
        report = validate_csv('id,name\n1,"two\nlines"\nx,b\n', SCHEMA)
        self.assertEqual(codes(report), [(4, "id", "invalid_type")])

    def test_malformed_record_stops_parsing(self) -> None:
        report = validate_csv('id,name\n1,a\n2,"b"x\n3,c\n', SCHEMA)
        self.assertEqual(codes(report), [(3, None, "malformed_record")])
        self.assertEqual(report.rows, ({"id": 1, "name": "a", "score": None, "active": None},))

    def test_malformed_header(self) -> None:
        report = validate_csv('"id"x,name\n', SCHEMA)
        self.assertEqual(codes(report), [(1, None, "malformed_record")])

    def test_format_errors(self) -> None:
        report = validate_csv("id,name\n1,a,b\nz,a\n", SCHEMA)
        self.assertEqual(
            format_errors(report),
            "line 2: field_count: expected 2 fields, got 3\n"
            "line 3, column 'id': invalid_type: 'z' is not a valid int",
        )
        self.assertEqual(format_errors(validate_csv("id,name\n", SCHEMA)), "")


class TestInputValidation(unittest.TestCase):
    def test_column_spec_rejects_bad_values(self) -> None:
        for kwargs in ({"name": ""}, {"name": " id"}, {"name": "id", "kind": "date"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ColumnSpec(**kwargs)
        with self.assertRaises(ValueError):
            ColumnSpec(3)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ColumnSpec("id", required="yes")  # type: ignore[arg-type]

    def test_schema_rejects_bad_columns(self) -> None:
        with self.assertRaises(ValueError):
            CsvSchema(())
        with self.assertRaises(ValueError):
            CsvSchema([ColumnSpec("id")])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CsvSchema((ColumnSpec("id"), ColumnSpec("id", "int")))
        with self.assertRaises(TypeError):
            CsvSchema(("id",))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CsvSchema((ColumnSpec("id"),), allow_extra=1)  # type: ignore[arg-type]

    def test_validate_csv_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            validate_csv(b"id\n", SCHEMA)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_csv("id\n", {"id": "int"})  # type: ignore[arg-type]
        for delimiter in ("", ";;", '"', "\n"):
            with self.subTest(delimiter=delimiter), self.assertRaises(ValueError):
                validate_csv("id\n", SCHEMA, delimiter=delimiter)

    def test_dataclasses_are_frozen(self) -> None:
        error = RowError(1, None, "empty_input", "no header row")
        with self.assertRaises(FrozenInstanceError):
            error.line = 2  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            SCHEMA.allow_extra = True  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
