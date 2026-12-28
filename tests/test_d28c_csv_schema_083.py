import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_csv_schema_083 import (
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
    (
        ColumnSpec("id", "int", minimum=1),
        ColumnSpec("name"),
        ColumnSpec("score", "float", required=False, minimum=0.0, maximum=100.0),
        ColumnSpec("active", "bool", required=False),
    )
)


def codes(report: ValidationReport) -> list[tuple[int, str, str]]:
    return [(e.row, e.column, e.code) for e in report.errors]


class TestValidateCsv(unittest.TestCase):
    def test_happy_path_coerces_types(self) -> None:
        text = "id,name,score,active\n1,Ada,99.5,yes\n2, Bob ,,FALSE\n"
        report = validate_csv(text, SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.header, ("id", "name", "score", "active"))
        self.assertEqual(
            report.records,
            (
                {"id": 1, "name": "Ada", "score": 99.5, "active": True},
                {"id": 2, "name": " Bob ", "score": None, "active": False},
            ),
        )

    def test_header_whitespace_and_column_order_and_crlf(self) -> None:
        text = " name , id \r\nAda,7\r\n"
        report = validate_csv(text, SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.records, ({"id": 7, "name": "Ada", "score": None, "active": None},))
        self.assertEqual(list(report.records[0]), ["id", "name", "score", "active"])

    def test_quoted_fields_with_commas_and_newlines(self) -> None:
        text = 'id,name\n1,"Lovelace, Ada"\n2,"multi\nline"\n3,ok\n'
        report = validate_csv(text, SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual([r["name"] for r in report.records], ["Lovelace, Ada", "multi\nline", "ok"])

    def test_header_only_has_no_records(self) -> None:
        report = validate_csv("id,name\n", SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.records, ())

    def test_empty_and_blank_input_reports_missing_header(self) -> None:
        for text in ("", "\n\n", " , \n"):
            with self.subTest(text=text):
                report = validate_csv(text, SCHEMA)
                self.assertEqual(codes(report), [(1, "", "missing_header")])
                self.assertEqual(report.header, ())

    def test_blank_rows_are_skipped_but_counted(self) -> None:
        text = "id,name\n\n1,a\n\nx,b\n"
        report = validate_csv(text, SCHEMA)
        self.assertEqual(codes(report), [(5, "id", "invalid_type")])
        self.assertEqual(report.records, ({"id": 1, "name": "a", "score": None, "active": None},))

    def test_header_errors_stop_row_validation(self) -> None:
        text = "id,id,,extra\nnot-an-int,x,y,z\n"
        report = validate_csv(text, SCHEMA)
        self.assertEqual(
            codes(report),
            [
                (1, "id", "duplicate_column"),
                (1, "", "blank_column"),
                (1, "extra", "unexpected_column"),
                (1, "name", "missing_column"),
            ],
        )
        self.assertEqual(report.records, ())

    def test_allow_extra_ignores_unknown_columns(self) -> None:
        schema = CsvSchema((ColumnSpec("id", "int"),), allow_extra=True)
        report = validate_csv("id,note\n3,hello\n", schema)
        self.assertTrue(report.ok)
        self.assertEqual(report.records, ({"id": 3},))

    def test_row_errors_in_column_order(self) -> None:
        text = "active,score,name,id\nmaybe,abc,,0\n"
        report = validate_csv(text, SCHEMA)
        self.assertEqual(
            codes(report),
            [
                (2, "active", "invalid_type"),
                (2, "score", "invalid_type"),
                (2, "name", "missing_value"),
                (2, "id", "out_of_range"),
            ],
        )
        self.assertEqual(report.records, ())

    def test_field_count_mismatch(self) -> None:
        text = "id,name\n1\n2,b,extra\n3,c\n"
        report = validate_csv(text, SCHEMA)
        self.assertEqual(codes(report), [(2, "", "field_count"), (3, "", "field_count")])
        self.assertEqual(report.errors[0].message, "expected 2 fields, got 1")
        self.assertEqual([r["id"] for r in report.records], [3])

    def test_malformed_quote_stops_parsing(self) -> None:
        report = validate_csv('id,name\n1,a\n2,"unterminated\n', SCHEMA)
        self.assertEqual(codes(report), [(3, "", "malformed")])
        self.assertEqual([r["id"] for r in report.records], [1])

    def test_malformed_header(self) -> None:
        report = validate_csv('"id"x,name\n', SCHEMA)
        self.assertEqual(codes(report), [(1, "", "malformed")])

    def test_boundary_values_are_inclusive(self) -> None:
        text = "id,name,score\n1,a,0\n2,b,100\n3,c,100.0001\n4,d,-0.5\n"
        report = validate_csv(text, SCHEMA)
        self.assertEqual(codes(report), [(4, "score", "out_of_range"), (5, "score", "out_of_range")])
        self.assertEqual([r["score"] for r in report.records], [0.0, 100.0])

    def test_deterministic_output(self) -> None:
        text = "id,name\nx,\n,y\n5,z\n"
        first = validate_csv(text, SCHEMA)
        second = validate_csv(text, SCHEMA)
        self.assertEqual(first, second)
        self.assertEqual(list(first.errors), sorted(first.errors))

    def test_invalid_arguments_raise(self) -> None:
        with self.assertRaises(TypeError):
            validate_csv(b"id\n", SCHEMA)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_csv("id\n", {"id": "int"})  # type: ignore[arg-type]


class TestCoerceValue(unittest.TestCase):
    def test_int(self) -> None:
        column = ColumnSpec("n", "int")
        self.assertEqual(coerce_value(" -42 ", column), -42)
        self.assertEqual(coerce_value("+7", column), 7)
        self.assertEqual(coerce_value("12345678901234567890", column), 12345678901234567890)
        for bad in ("1.0", "1_000", "0x10", "١٢"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                coerce_value(bad, column)

    def test_float(self) -> None:
        column = ColumnSpec("f", "float")
        self.assertEqual(coerce_value("1e3", column), 1000.0)
        self.assertEqual(coerce_value(".5", column), 0.5)
        self.assertEqual(coerce_value("-2.", column), -2.0)
        for bad in ("nan", "inf", "1e999", "1_0", "1.2.3", "."):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                coerce_value(bad, column)

    def test_bool(self) -> None:
        column = ColumnSpec("b", "bool")
        for raw, expected in (("TRUE", True), ("yes", True), ("1", True), ("False", False), ("no", False), ("0", False)):
            with self.subTest(raw=raw):
                self.assertIs(coerce_value(raw, column), expected)
        with self.assertRaises(ValueError):
            coerce_value("y", column)

    def test_str_preserved_and_empty_handling(self) -> None:
        self.assertEqual(coerce_value("  x ", ColumnSpec("s")), "  x ")
        self.assertIsNone(coerce_value("   ", ColumnSpec("s", required=False)))
        with self.assertRaises(ValueError):
            coerce_value("", ColumnSpec("s"))

    def test_bounds(self) -> None:
        column = ColumnSpec("n", "int", minimum=-1, maximum=1)
        self.assertEqual([coerce_value(v, column) for v in ("-1", "0", "1")], [-1, 0, 1])
        for bad in ("-2", "2"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                coerce_value(bad, column)

    def test_invalid_arguments_raise(self) -> None:
        with self.assertRaises(TypeError):
            coerce_value(1, ColumnSpec("n", "int"))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            coerce_value("1", "int")  # type: ignore[arg-type]


class TestValidateHeader(unittest.TestCase):
    def test_valid_header(self) -> None:
        self.assertEqual(validate_header(["id", "name"], SCHEMA), ())
        self.assertEqual(validate_header(("name", "id", "active", "score"), SCHEMA), ())

    def test_missing_required_columns_in_schema_order(self) -> None:
        errors = validate_header(["score"], SCHEMA)
        self.assertEqual([(e.column, e.code) for e in errors], [("id", "missing_column"), ("name", "missing_column")])

    def test_invalid_arguments_raise(self) -> None:
        for header in ("id,name", ["id", 2]):
            with self.subTest(header=header), self.assertRaises(TypeError):
                validate_header(header, SCHEMA)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_header(["id"], None)  # type: ignore[arg-type]


class TestSchemaValidation(unittest.TestCase):
    def test_invalid_column_specs(self) -> None:
        for kwargs, exc in (
            ({"name": ""}, ValueError),
            ({"name": " id"}, ValueError),
            ({"name": 5}, ValueError),
            ({"name": "x", "type": "date"}, ValueError),
            ({"name": "x", "required": "yes"}, TypeError),
            ({"name": "x", "minimum": 1}, ValueError),
            ({"name": "x", "type": "int", "minimum": "1"}, TypeError),
            ({"name": "x", "type": "int", "maximum": True}, TypeError),
            ({"name": "x", "type": "float", "maximum": float("inf")}, TypeError),
            ({"name": "x", "type": "int", "minimum": 2, "maximum": 1}, ValueError),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(exc):
                ColumnSpec(**kwargs)  # type: ignore[arg-type]

    def test_invalid_schemas(self) -> None:
        for columns, exc in (
            ((), ValueError),
            ("id", TypeError),
            (("id",), TypeError),
            ((ColumnSpec("id"), ColumnSpec("id")), ValueError),
        ):
            with self.subTest(columns=columns), self.assertRaises(exc):
                CsvSchema(columns)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CsvSchema((ColumnSpec("id"),), allow_extra=1)  # type: ignore[arg-type]

    def test_list_columns_normalised_to_tuple(self) -> None:
        schema = CsvSchema([ColumnSpec("id")])  # type: ignore[arg-type]
        self.assertEqual(schema.columns, (ColumnSpec("id"),))

    def test_dataclasses_are_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            SCHEMA.allow_extra = True  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            RowError(1, "", "x", "y").row = 2  # type: ignore[misc]


class TestFormatReport(unittest.TestCase):
    def test_ok_report(self) -> None:
        self.assertEqual(format_report(validate_csv("id,name\n1,a\n", SCHEMA)), "ok\n")

    def test_error_lines(self) -> None:
        report = validate_csv("id,name\nx,a\n1\n", SCHEMA)
        self.assertEqual(
            format_report(report),
            "row 2, column 'id': invalid_type: expected int, got 'x'\n"
            "row 3: field_count: expected 2 fields, got 1\n",
        )

    def test_rejects_non_report(self) -> None:
        with self.assertRaises(TypeError):
            format_report("ok")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
