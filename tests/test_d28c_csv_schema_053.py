import unittest

from repo_ready.d28c_csv_schema_053 import (
    ColumnSpec,
    CsvError,
    CsvSchema,
    coerce_value,
    validate_csv,
    validate_header,
)

SCHEMA = CsvSchema(
    (
        ColumnSpec("id", "int"),
        ColumnSpec("name"),
        ColumnSpec("score", "float", nullable=True),
        ColumnSpec("active", "bool", required=False),
    )
)


def codes(report_or_errors):
    errors = getattr(report_or_errors, "errors", report_or_errors)
    return [(e.row, e.column, e.code, e.name) for e in errors]


class TestColumnSpec(unittest.TestCase):
    def test_defaults(self) -> None:
        spec = ColumnSpec("name")
        self.assertEqual((spec.type, spec.required, spec.nullable), ("str", True, False))

    def test_rejects_invalid_arguments(self) -> None:
        cases = [
            ({"name": 3}, TypeError),
            ({"name": ""}, ValueError),
            ({"name": "   "}, ValueError),
            ({"name": " id"}, ValueError),
            ({"name": "id", "type": "date"}, ValueError),
            ({"name": "id", "required": 1}, TypeError),
            ({"name": "id", "nullable": "no"}, TypeError),
        ]
        for kwargs, exc in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(exc):
                    ColumnSpec(**kwargs)


class TestCsvSchema(unittest.TestCase):
    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            CsvSchema([ColumnSpec("id")])
        with self.assertRaises(ValueError):
            CsvSchema(())
        with self.assertRaises(TypeError):
            CsvSchema(("id",))
        with self.assertRaises(ValueError):
            CsvSchema((ColumnSpec("id"), ColumnSpec("id", "int")))
        with self.assertRaises(TypeError):
            CsvSchema((ColumnSpec("id"),), allow_extra_columns="yes")

    def test_column_lookup(self) -> None:
        self.assertEqual(SCHEMA.column("id"), ColumnSpec("id", "int"))
        self.assertIsNone(SCHEMA.column("missing"))


class TestCoerceValue(unittest.TestCase):
    def test_valid_values(self) -> None:
        cases = [
            (" hi ", "str", "hi"),
            ("42", "int", 42),
            ("-7", "int", -7),
            ("+0", "int", 0),
            (" 12 ", "int", 12),
            ("1.5", "float", 1.5),
            ("-2", "float", -2.0),
            ("1e3", "float", 1000.0),
            ("TRUE", "bool", True),
            ("yes", "bool", True),
            ("1", "bool", True),
            ("False", "bool", False),
            ("no", "bool", False),
            ("0", "bool", False),
        ]
        for raw, column_type, expected in cases:
            with self.subTest(raw=raw, column_type=column_type):
                value = coerce_value(raw, column_type)
                self.assertEqual(value, expected)
                self.assertIs(type(value), type(expected))

    def test_invalid_values(self) -> None:
        cases = [
            ("", "int"),
            ("1.0", "int"),
            ("+-1", "int"),
            ("--1", "int"),
            ("1_000", "int"),
            ("²", "int"),
            ("abc", "float"),
            ("nan", "float"),
            ("inf", "float"),
            ("-Infinity", "float"),
            ("maybe", "bool"),
            ("2", "bool"),
        ]
        for raw, column_type in cases:
            with self.subTest(raw=raw, column_type=column_type):
                with self.assertRaises(ValueError):
                    coerce_value(raw, column_type)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            coerce_value(5, "int")
        with self.assertRaises(ValueError):
            coerce_value("5", "decimal")


class TestValidateHeader(unittest.TestCase):
    def test_valid_header(self) -> None:
        self.assertEqual(validate_header(["id", "name", "score"], SCHEMA), [])
        self.assertEqual(validate_header(("active", " id ", "score", "name"), SCHEMA), [])

    def test_reports_all_problems_in_order(self) -> None:
        errors = validate_header(["name", "extra", "", "name"], SCHEMA)
        self.assertEqual(
            codes(errors),
            [
                (1, -1, "missing_column", "id"),
                (1, -1, "missing_column", "score"),
                (1, 1, "unexpected_column", "extra"),
                (1, 2, "blank_column", ""),
                (1, 3, "duplicate_column", "name"),
            ],
        )
        self.assertTrue(all(e.message for e in errors))

    def test_allow_extra_columns(self) -> None:
        schema = CsvSchema((ColumnSpec("id"),), allow_extra_columns=True)
        self.assertEqual(validate_header(["id", "notes"], schema), [])

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            validate_header("id,name", SCHEMA)
        with self.assertRaises(TypeError):
            validate_header(["id", 2], SCHEMA)
        with self.assertRaises(TypeError):
            validate_header(["id"], object())


class TestValidateCsv(unittest.TestCase):
    def test_happy_path(self) -> None:
        text = "id,name,score,active\r\n1,Ada,9.5,yes\r\n2,Bob,,no\r\n"
        report = validate_csv(text, SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.header, ("id", "name", "score", "active"))
        self.assertEqual(
            report.rows,
            (
                {"id": 1, "name": "Ada", "score": 9.5, "active": True},
                {"id": 2, "name": "Bob", "score": None, "active": False},
            ),
        )

    def test_rows_follow_schema_order_and_fill_absent_optional(self) -> None:
        report = validate_csv("score,name,id\n3,Cy,7\n", SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(list(report.rows[0]), ["id", "name", "score", "active"])
        self.assertEqual(report.rows[0], {"id": 7, "name": "Cy", "score": 3.0, "active": None})

    def test_header_only(self) -> None:
        report = validate_csv("id,name,score\n", SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.rows, ())

    def test_empty_input(self) -> None:
        for text in ["", "\n", "\r\n\r\n"]:
            with self.subTest(text=text):
                report = validate_csv(text, SCHEMA)
                self.assertFalse(report.ok)
                self.assertEqual(codes(report), [(1, -1, "empty_input", "")])
                self.assertEqual((report.header, report.rows), ((), ()))

    def test_header_errors_skip_rows(self) -> None:
        report = validate_csv("id,name,bogus\nx,y,z\n", SCHEMA)
        self.assertEqual(
            codes(report),
            [(1, -1, "missing_column", "score"), (1, 2, "unexpected_column", "bogus")],
        )
        self.assertEqual(report.rows, ())

    def test_header_after_blank_lines_uses_its_record_number(self) -> None:
        report = validate_csv("\n\nid,name\n", SCHEMA)
        self.assertEqual(codes(report), [(3, -1, "missing_column", "score")])

    def test_row_errors_are_sorted_and_bad_rows_excluded(self) -> None:
        text = (
            "id,name,score\n"
            "1,Ada,1.0\n"
            "x,,abc\n"
            "3,Cy\n"
            "\n"
            "4,Di,2.5,extra\n"
            "5,Ed,inf\n"
            "6,Fe,\n"
        )
        report = validate_csv(text, SCHEMA)
        self.assertFalse(report.ok)
        self.assertEqual(
            codes(report),
            [
                (3, 0, "invalid_type", "id"),
                (3, 1, "empty_value", "name"),
                (3, 2, "invalid_type", "score"),
                (4, -1, "field_count", ""),
                (6, -1, "field_count", ""),
                (7, 2, "invalid_type", "score"),
            ],
        )
        self.assertEqual([row["id"] for row in report.rows], [1, 6])

    def test_extra_columns_dropped_when_allowed(self) -> None:
        schema = CsvSchema((ColumnSpec("id", "int"),), allow_extra_columns=True)
        report = validate_csv("id,notes\n1,anything\n", schema)
        self.assertTrue(report.ok)
        self.assertEqual(report.rows, ({"id": 1},))

    def test_quoted_fields_and_custom_delimiter(self) -> None:
        text = 'id;name;score\n1;"Smith; J.";"2.0"\n'
        report = validate_csv(text, SCHEMA, delimiter=";")
        self.assertTrue(report.ok)
        self.assertEqual(report.rows[0]["name"], "Smith; J.")

    def test_malformed_quoting(self) -> None:
        report = validate_csv('id,name,score\n1,"Ada"x,2\n', SCHEMA)
        self.assertEqual(codes(report), [(2, -1, "malformed_record", "")])
        self.assertEqual(report.rows, ())

    def test_deterministic(self) -> None:
        text = "id,name,score\nq,,z\n2,,\n"
        self.assertEqual(validate_csv(text, SCHEMA), validate_csv(text, SCHEMA))

    def test_error_ordering_ignores_message(self) -> None:
        self.assertEqual(CsvError(2, 0, "x", "a", "one"), CsvError(2, 0, "x", "a", "two"))
        self.assertLess(CsvError(2, 5, "z"), CsvError(3, -1, "a"))

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            validate_csv(b"id\n1\n", SCHEMA)
        with self.assertRaises(TypeError):
            validate_csv("id\n", {"id": "int"})
        for delimiter in ["", ",,", '"', "\n"]:
            with self.subTest(delimiter=delimiter):
                with self.assertRaises(ValueError):
                    validate_csv("id\n", SCHEMA, delimiter=delimiter)


if __name__ == "__main__":
    unittest.main()
