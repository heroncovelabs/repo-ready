import unittest

from repo_ready.d28c_csv_schema_033 import (
    TYPE_NAMES,
    ColumnSpec,
    CsvSchema,
    CsvSchemaError,
    CsvValidationReport,
    RowError,
    coerce_value,
    validate_csv_text,
    validate_header,
)

SCHEMA = CsvSchema(
    columns=(
        ColumnSpec("name"),
        ColumnSpec("count", type="int"),
        ColumnSpec("ratio", type="float", nullable=True),
        ColumnSpec("active", type="bool", required=False),
    )
)


class TestColumnSpec(unittest.TestCase):
    def test_defaults(self) -> None:
        spec = ColumnSpec("a")
        self.assertEqual((spec.type, spec.required, spec.nullable), ("str", True, False))

    def test_rejects_invalid_arguments(self) -> None:
        bad = [
            dict(name=""),
            dict(name=" a"),
            dict(name=1),
            dict(name="a", type="date"),
            dict(name="a", type=None),
            dict(name="a", required=1),
            dict(name="a", nullable="yes"),
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(CsvSchemaError):
                    ColumnSpec(**kwargs)

    def test_type_names(self) -> None:
        self.assertEqual(TYPE_NAMES, frozenset({"str", "int", "float", "bool"}))


class TestCsvSchema(unittest.TestCase):
    def test_rejects_invalid_arguments(self) -> None:
        bad = [
            dict(columns=[ColumnSpec("a")]),
            dict(columns=()),
            dict(columns=("a",)),
            dict(columns=(ColumnSpec("a"), ColumnSpec("a"))),
            dict(columns=(ColumnSpec("a"),), allow_extra_columns=0),
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(CsvSchemaError):
                    CsvSchema(**kwargs)

    def test_rejects_wrong_type_on_schema_argument(self) -> None:
        with self.assertRaises(CsvSchemaError):
            validate_header(["name"], {"name": 1})
        with self.assertRaises(CsvSchemaError):
            validate_csv_text("name\n", None)


class TestValidateHeader(unittest.TestCase):
    def test_happy_path_returns_no_errors(self) -> None:
        self.assertEqual(validate_header(["name", "count", "ratio"], SCHEMA), ())

    def test_column_order_is_free(self) -> None:
        self.assertEqual(validate_header(("ratio", "count", "name"), SCHEMA), ())

    def test_missing_required_column(self) -> None:
        errors = validate_header(["count", "ratio"], SCHEMA)
        self.assertEqual(errors, (RowError(1, "name", "required column missing"),))

    def test_missing_optional_column_is_fine(self) -> None:
        self.assertEqual(validate_header(["name", "count", "ratio"], SCHEMA), ())

    def test_unexpected_column_rejected_by_default(self) -> None:
        errors = validate_header(["name", "count", "ratio", "zzz"], SCHEMA)
        self.assertEqual(errors, (RowError(1, "zzz", "unexpected column"),))

    def test_unexpected_column_allowed_when_configured(self) -> None:
        schema = CsvSchema(columns=(ColumnSpec("name"),), allow_extra_columns=True)
        self.assertEqual(validate_header(["name", "extra"], schema), ())

    def test_duplicate_column(self) -> None:
        errors = validate_header(["name", "count", "ratio", "name"], SCHEMA)
        self.assertEqual(errors, (RowError(1, "name", "duplicate column in header"),))

    def test_empty_and_padded_names(self) -> None:
        errors = validate_header(["name", "count", "ratio", ""], SCHEMA)
        self.assertEqual(
            errors, (RowError(1, None, "empty or padded column name in header"),)
        )
        errors = validate_header(["name", " count", "ratio"], SCHEMA)
        self.assertEqual(
            errors,
            (
                RowError(1, None, "empty or padded column name in header"),
                RowError(1, "count", "required column missing"),
            ),
        )

    def test_errors_sorted_deterministically(self) -> None:
        errors = validate_header(["zz", "aa", "aa"], SCHEMA)
        self.assertEqual(
            errors,
            (
                RowError(1, "aa", "duplicate column in header"),
                RowError(1, "aa", "unexpected column"),
                RowError(1, "count", "required column missing"),
                RowError(1, "name", "required column missing"),
                RowError(1, "ratio", "required column missing"),
                RowError(1, "zz", "unexpected column"),
            ),
        )

    def test_rejects_non_string_header_cells(self) -> None:
        for header in (["name", 1], ["name", None], [["name"]], "name"):
            with self.subTest(header=header):
                with self.assertRaises(CsvSchemaError):
                    validate_header(header, SCHEMA)

    def test_rejects_non_sequence_header(self) -> None:
        with self.assertRaises(CsvSchemaError):
            validate_header(None, SCHEMA)
        with self.assertRaises(CsvSchemaError):
            validate_header({"name"}, SCHEMA)

    def test_unhashable_nested_cell_is_error_not_typeerror(self) -> None:
        with self.assertRaises(CsvSchemaError):
            validate_header([["a"], "name"], SCHEMA)


class TestCoerceValue(unittest.TestCase):
    def test_str(self) -> None:
        self.assertEqual(coerce_value("  hi ", "str"), "  hi ")

    def test_int(self) -> None:
        self.assertEqual(coerce_value(" 42 ", "int"), 42)
        self.assertEqual(coerce_value("-7", "int"), -7)
        self.assertEqual(coerce_value("+0", "int"), 0)

    def test_int_huge_digits_is_error(self) -> None:
        with self.assertRaises(CsvSchemaError):
            coerce_value("9" * 5000, "int")

    def test_error_message_is_bounded_for_long_cells(self) -> None:
        with self.assertRaises(CsvSchemaError) as ctx:
            coerce_value("x" * 5000, "int")
        self.assertLess(len(str(ctx.exception)), 100)

    def test_int_rejects_malformed(self) -> None:
        for raw in ("1.0", "1_000", "0x10", "--1", "1 2", "abc"):
            with self.subTest(raw=raw):
                with self.assertRaises(CsvSchemaError):
                    coerce_value(raw, "int")

    def test_float(self) -> None:
        self.assertEqual(coerce_value("1.5", "float"), 1.5)
        self.assertEqual(coerce_value(".5", "float"), 0.5)
        self.assertEqual(coerce_value("-2e3", "float"), -2000.0)

    def test_float_rejects_non_finite_and_overflow(self) -> None:
        for raw in ("nan", "inf", "-Infinity", "1e400"):
            with self.subTest(raw=raw):
                with self.assertRaises(CsvSchemaError):
                    coerce_value(raw, "float")

    def test_float_rejects_malformed(self) -> None:
        for raw in ("1_0", "1,5", "e5", "."):
            with self.subTest(raw=raw):
                with self.assertRaises(CsvSchemaError):
                    coerce_value(raw, "float")

    def test_bool_words(self) -> None:
        for raw in ("true", "YES", " 1 ", "True"):
            with self.subTest(raw=raw):
                self.assertIs(coerce_value(raw, "bool"), True)
        for raw in ("false", "No", "0"):
            with self.subTest(raw=raw):
                self.assertIs(coerce_value(raw, "bool"), False)

    def test_bool_rejects_other_words(self) -> None:
        for raw in ("maybe", "2", "t"):
            with self.subTest(raw=raw):
                with self.assertRaises(CsvSchemaError):
                    coerce_value(raw, "bool")

    def test_empty_cells(self) -> None:
        self.assertIsNone(coerce_value("", "int", nullable=True))
        self.assertIsNone(coerce_value("   ", "float", nullable=True))
        self.assertIsNone(coerce_value("", "str", nullable=True))
        with self.assertRaises(CsvSchemaError):
            coerce_value("", "int")
        with self.assertRaises(CsvSchemaError):
            coerce_value("  ", "bool")
        with self.assertRaises(CsvSchemaError):
            coerce_value("", "str")

    def test_rejects_wrong_argument_types(self) -> None:
        with self.assertRaises(CsvSchemaError):
            coerce_value(None, "int")
        with self.assertRaises(CsvSchemaError):
            coerce_value(5, "int")
        with self.assertRaises(CsvSchemaError):
            coerce_value("1", "decimal")
        with self.assertRaises(CsvSchemaError):
            coerce_value("1", ["int"])
        with self.assertRaises(CsvSchemaError):
            coerce_value("1", "int", nullable=None)


class TestValidateCsvText(unittest.TestCase):
    def test_happy_path(self) -> None:
        report = validate_csv_text("name,count,ratio,active\na,1,0.5,yes\nb,2,,false\n", SCHEMA)
        self.assertIsInstance(report, CsvValidationReport)
        self.assertTrue(report.ok)
        self.assertEqual(report.errors, ())
        self.assertEqual(
            report.rows,
            (
                (2, {"name": "a", "count": 1, "ratio": 0.5, "active": True}),
                (3, {"name": "b", "count": 2, "ratio": None, "active": False}),
            ),
        )

    def test_empty_document_reports_missing_header(self) -> None:
        report = validate_csv_text("", SCHEMA)
        self.assertFalse(report.ok)
        self.assertEqual(report.errors, (RowError(1, None, "missing header row"),))

    def test_blank_lines_are_skipped(self) -> None:
        report = validate_csv_text("\nname,count\n\na,1\n\n", CsvSchema((ColumnSpec("name"), ColumnSpec("count", type="int"))))
        self.assertTrue(report.ok)
        self.assertEqual(report.rows, ((4, {"name": "a", "count": 1}),))

    def test_header_only_has_no_rows(self) -> None:
        report = validate_csv_text("name,count,ratio\n", SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.rows, ())

    def test_wrong_field_count(self) -> None:
        report = validate_csv_text("name,count,ratio\na,1\nb,2,1.0,extra\n", SCHEMA)
        self.assertEqual(
            report.errors,
            (
                RowError(2, None, "expected 3 fields, found 2"),
                RowError(3, None, "expected 3 fields, found 4"),
            ),
        )
        self.assertEqual(report.rows, ())

    def test_cell_coercion_errors_are_reported_per_cell(self) -> None:
        text = "name,count,ratio\na,x,nan\nb,3,1.5\n"
        report = validate_csv_text(text, SCHEMA)
        self.assertEqual(
            [(e.line, e.column) for e in report.errors],
            [(2, "count"), (2, "ratio")],
        )
        self.assertEqual(report.rows, ((3, {"name": "b", "count": 3, "ratio": 1.5}),))

    def test_empty_non_nullable_cell_reported(self) -> None:
        report = validate_csv_text("name,count,ratio\n,1,\n", SCHEMA)
        self.assertEqual(report.errors, (RowError(2, "name", "empty value"),))

    def test_missing_required_header_column_reported_once(self) -> None:
        report = validate_csv_text("count,ratio\n1,2.0\n", SCHEMA)
        self.assertEqual(report.errors, (RowError(1, "name", "required column missing"),))
        self.assertEqual(report.rows, ((2, {"count": 1, "ratio": 2.0}),))

    def test_quoted_fields_and_embedded_newlines(self) -> None:
        schema = CsvSchema((ColumnSpec("name"), ColumnSpec("count", type="int")))
        report = validate_csv_text('name,count\n"a,b",1\n"line\nbreak",2\n', schema)
        self.assertTrue(report.ok)
        self.assertEqual(
            report.rows,
            ((2, {"name": "a,b", "count": 1}), (4, {"name": "line\nbreak", "count": 2})),
        )

    def test_malformed_csv_stops_with_error(self) -> None:
        schema = CsvSchema((ColumnSpec("name"),))
        report = validate_csv_text('name\n"unterminated\n', schema)
        self.assertFalse(report.ok)
        self.assertEqual(len(report.errors), 1)
        self.assertEqual(report.errors[0].column, None)
        self.assertTrue(report.errors[0].message.startswith("malformed CSV"))

    def test_errors_sorted_by_line_then_column(self) -> None:
        text = "name,count,ratio\nb,x,y\na,z,nan\n"
        report = validate_csv_text(text, SCHEMA)
        keys = [(e.line, e.column or "", e.message) for e in report.errors]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(
            [(e.line, e.column) for e in report.errors],
            [(2, "count"), (2, "ratio"), (3, "count"), (3, "ratio")],
        )

    def test_output_is_deterministic(self) -> None:
        text = "name,count,ratio\nb,x,y\na,z,nan\n"
        self.assertEqual(validate_csv_text(text, SCHEMA), validate_csv_text(text, SCHEMA))

    def test_unexpected_header_column_reported(self) -> None:
        report = validate_csv_text("name,count,ratio,extra\na,1,1.0,q\n", SCHEMA)
        self.assertEqual(report.errors, (RowError(1, "extra", "unexpected column"),))

    def test_rejects_non_str_text(self) -> None:
        for text in (None, b"name\n", 5, ["name"]):
            with self.subTest(text=text):
                with self.assertRaises(CsvSchemaError):
                    validate_csv_text(text, SCHEMA)

    def test_row_error_is_frozen(self) -> None:
        error = RowError(1, None, "x")
        with self.assertRaises(AttributeError):
            error.line = 2  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
