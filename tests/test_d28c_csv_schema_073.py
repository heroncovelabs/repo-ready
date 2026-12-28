import dataclasses
import unittest

from repo_ready.d28c_csv_schema_073 import (
    BOOL,
    COLUMN_TYPES,
    FLOAT,
    INT,
    STR,
    ColumnSpec,
    CsvSchema,
    CsvSchemaError,
    RowError,
    ValidationReport,
    coerce_value,
    missing_required_columns,
    parse_header,
    validate_csv_text,
)

SCHEMA = CsvSchema(
    (
        ColumnSpec("id", INT),
        ColumnSpec("name", STR),
        ColumnSpec("score", FLOAT),
        ColumnSpec("active", BOOL, required=False),
    )
)


class TestColumnSpec(unittest.TestCase):
    def test_defaults(self) -> None:
        spec = ColumnSpec("a")
        self.assertEqual((spec.name, spec.type, spec.required), ("a", STR, True))

    def test_rejects_non_str_name(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec(1)  # type: ignore[arg-type]

    def test_rejects_list_name_without_unhashable_error(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec(["a"])  # type: ignore[arg-type]

    def test_rejects_empty_or_padded_name(self) -> None:
        for name in ("", "  ", " a", "a "):
            with self.subTest(name=name):
                with self.assertRaises(CsvSchemaError):
                    ColumnSpec(name)

    def test_rejects_unknown_type(self) -> None:
        with self.assertRaises(CsvSchemaError):
            ColumnSpec("a", "date")

    def test_rejects_unhashable_type(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec("a", ["int"])  # type: ignore[arg-type]

    def test_rejects_non_bool_required(self) -> None:
        for value in (1, 0, "yes", None, []):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    ColumnSpec("a", STR, value)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ColumnSpec("a").name = "b"  # type: ignore[misc]


class TestCsvSchema(unittest.TestCase):
    def test_names_in_order(self) -> None:
        self.assertEqual(SCHEMA.names, ("id", "name", "score", "active"))

    def test_accepts_list_and_stores_tuple(self) -> None:
        schema = CsvSchema([ColumnSpec("a")])  # type: ignore[arg-type]
        self.assertIsInstance(schema.columns, tuple)

    def test_rejects_empty(self) -> None:
        for columns in ((), []):
            with self.subTest(columns=columns):
                with self.assertRaises(CsvSchemaError):
                    CsvSchema(columns)

    def test_rejects_non_sequence(self) -> None:
        for columns in ("ab", None, 3, {"a": 1}):
            with self.subTest(columns=columns):
                with self.assertRaises(TypeError):
                    CsvSchema(columns)  # type: ignore[arg-type]

    def test_rejects_non_column_spec_items(self) -> None:
        for item in ("a", ["a"], None):
            with self.subTest(item=item):
                with self.assertRaises(TypeError):
                    CsvSchema((item,))  # type: ignore[arg-type]

    def test_rejects_duplicate_names(self) -> None:
        with self.assertRaises(CsvSchemaError):
            CsvSchema((ColumnSpec("a"), ColumnSpec("a", INT)))


class TestParseHeader(unittest.TestCase):
    def test_strips_names(self) -> None:
        self.assertEqual(parse_header([" id ", "name"]), ("id", "name"))

    def test_accepts_tuple(self) -> None:
        self.assertEqual(parse_header(("a",)), ("a",))

    def test_rejects_bare_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_header("id,name")  # type: ignore[arg-type]

    def test_rejects_non_str_field(self) -> None:
        for field in (1, None, ["a"]):
            with self.subTest(field=field):
                with self.assertRaises(TypeError):
                    parse_header(["a", field])  # type: ignore[list-item]

    def test_rejects_blank_name(self) -> None:
        with self.assertRaises(CsvSchemaError):
            parse_header(["a", "   "])

    def test_rejects_duplicates_with_sorted_message(self) -> None:
        with self.assertRaisesRegex(CsvSchemaError, r"\['a', 'b'\]"):
            parse_header(["b", "a", "b", "a", "c"])

    def test_empty_header_is_empty_tuple(self) -> None:
        self.assertEqual(parse_header([]), ())


class TestMissingRequiredColumns(unittest.TestCase):
    def test_reports_missing_required_in_schema_order(self) -> None:
        self.assertEqual(missing_required_columns(["name"], SCHEMA), ("id", "score"))

    def test_optional_columns_are_never_reported(self) -> None:
        self.assertEqual(missing_required_columns(["id", "name", "score"], SCHEMA), ())

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            missing_required_columns(["id"], ["id"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            missing_required_columns("id", SCHEMA)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            missing_required_columns([["id"]], SCHEMA)  # type: ignore[list-item]


class TestCoerceValue(unittest.TestCase):
    def test_str_is_stripped(self) -> None:
        self.assertEqual(coerce_value("  hi  ", STR), "hi")

    def test_int_forms(self) -> None:
        cases = {"0": 0, "-7": -7, "+3": 3, " 42 ": 42, "007": 7}
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(coerce_value(raw, INT), expected)

    def test_int_rejects_non_integers(self) -> None:
        for raw in ("1.0", "1e3", "abc", "--1", "1_000", "", " ", "٣"):
            with self.subTest(raw=raw):
                with self.assertRaises(CsvSchemaError):
                    coerce_value(raw, INT)

    def test_int_huge_digit_string_is_error_not_crash(self) -> None:
        with self.assertRaises(CsvSchemaError):
            coerce_value("9" * 5000, INT)

    def test_float_forms(self) -> None:
        cases = {"1": 1.0, "-2.5": -2.5, ".5": 0.5, "3.": 3.0, "1e3": 1000.0, "2E-2": 0.02}
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(coerce_value(raw, FLOAT), expected)

    def test_float_rejects_non_finite_and_garbage(self) -> None:
        for raw in ("nan", "inf", "-Infinity", "1e999", "1,5", "x", "", "."):
            with self.subTest(raw=raw):
                with self.assertRaises(CsvSchemaError):
                    coerce_value(raw, FLOAT)

    def test_float_huge_digit_string_is_error(self) -> None:
        with self.assertRaises(CsvSchemaError):
            coerce_value("9" * 5000, FLOAT)

    def test_bool_tokens(self) -> None:
        for raw in ("true", "TRUE", "yes", "1", " No ", "false", "0", "FALSE"):
            with self.subTest(raw=raw):
                self.assertIsInstance(coerce_value(raw, BOOL), bool)
        self.assertIs(coerce_value("Yes", BOOL), True)
        self.assertIs(coerce_value("no", BOOL), False)

    def test_bool_rejects_other_tokens(self) -> None:
        for raw in ("maybe", "2", "t", "on"):
            with self.subTest(raw=raw):
                with self.assertRaises(CsvSchemaError):
                    coerce_value(raw, BOOL)

    def test_rejects_non_str_value(self) -> None:
        for raw in (1, 1.0, None, True, ["1"], b"1"):
            with self.subTest(raw=raw):
                with self.assertRaises(TypeError):
                    coerce_value(raw, INT)  # type: ignore[arg-type]

    def test_rejects_non_str_or_unknown_type(self) -> None:
        with self.assertRaises(TypeError):
            coerce_value("1", ["int"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            coerce_value("1", None)  # type: ignore[arg-type]
        with self.assertRaises(CsvSchemaError):
            coerce_value("1", "date")

    def test_column_types_constant(self) -> None:
        self.assertEqual(COLUMN_TYPES, frozenset({"str", "int", "float", "bool"}))


class TestValidateCsvTextHappy(unittest.TestCase):
    def test_valid_document(self) -> None:
        text = "id,name,score,active\n1,alice,2.5,yes\n2,bob,3,no\n"
        report = validate_csv_text(text, SCHEMA)
        self.assertIsInstance(report, ValidationReport)
        self.assertTrue(report.ok)
        self.assertEqual(
            report.rows,
            (
                {"id": 1, "name": "alice", "score": 2.5, "active": True},
                {"id": 2, "name": "bob", "score": 3.0, "active": False},
            ),
        )

    def test_header_only_yields_no_rows(self) -> None:
        report = validate_csv_text("id,name,score\n", SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.rows, ())

    def test_extra_columns_are_ignored(self) -> None:
        text = "extra,id,name,score\nzz,5,x,1\n"
        report = validate_csv_text(text, SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.rows[0], {"id": 5, "name": "x", "score": 1.0, "active": None})

    def test_header_whitespace_and_column_reordering(self) -> None:
        text = " score , name , id \r\n 1.5 , a , 9 \r\n"
        report = validate_csv_text(text, SCHEMA)
        self.assertEqual(report.rows, ({"id": 9, "name": "a", "score": 1.5, "active": None},))

    def test_optional_missing_cell_is_none(self) -> None:
        report = validate_csv_text("id,name,score,active\n1,a,1,\n", SCHEMA)
        self.assertTrue(report.ok)
        self.assertIsNone(report.rows[0]["active"])

    def test_optional_column_absent_from_header_is_none(self) -> None:
        report = validate_csv_text("id,name,score\n1,a,1\n", SCHEMA)
        self.assertTrue(report.ok)
        self.assertIsNone(report.rows[0]["active"])

    def test_quoted_fields_with_commas_and_newlines(self) -> None:
        schema = CsvSchema((ColumnSpec("note"), ColumnSpec("n", INT)))
        report = validate_csv_text('note,n\n"a,b\nc",3\n', schema)
        self.assertEqual(report.rows, ({"note": "a,b\nc", "n": 3},))

    def test_blank_lines_are_skipped(self) -> None:
        report = validate_csv_text("id,name,score\n\n1,a,1\n\n  \n2,b,2\n", SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual([r["id"] for r in report.rows], [1, 2])

    def test_rows_keep_document_order(self) -> None:
        schema = CsvSchema((ColumnSpec("n", INT),))
        report = validate_csv_text("n\n3\n1\n2\n", schema)
        self.assertEqual([r["n"] for r in report.rows], [3, 1, 2])

    def test_report_is_frozen(self) -> None:
        report = validate_csv_text("id,name,score\n", SCHEMA)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.errors = ()  # type: ignore[misc]


class TestValidateCsvTextErrors(unittest.TestCase):
    def test_empty_text_reports_missing_header(self) -> None:
        report = validate_csv_text("", SCHEMA)
        self.assertFalse(report.ok)
        self.assertEqual(report.errors, (RowError(1, None, "missing header row"),))

    def test_blank_only_text_reports_missing_header(self) -> None:
        report = validate_csv_text("\n\n  \n", SCHEMA)
        self.assertEqual(report.errors, (RowError(1, None, "missing header row"),))

    def test_missing_required_columns_reported_on_header_line(self) -> None:
        report = validate_csv_text("name\n1,a\n", SCHEMA)
        self.assertEqual(
            report.errors,
            (
                RowError(1, "id", "required column missing from header"),
                RowError(1, "score", "required column missing from header"),
            ),
        )
        self.assertEqual(report.rows, ())

    def test_duplicate_header_is_fatal(self) -> None:
        report = validate_csv_text("id,id\n1,2\n", SCHEMA)
        self.assertEqual(len(report.errors), 1)
        self.assertEqual(report.errors[0].line, 1)
        self.assertEqual(report.rows, ())

    def test_blank_header_name_is_fatal(self) -> None:
        report = validate_csv_text("id,,name,score\n", SCHEMA)
        self.assertEqual(report.errors[0].line, 1)
        self.assertIn("blank", report.errors[0].message)

    def test_too_many_fields(self) -> None:
        report = validate_csv_text("id,name,score\n1,a,1,extra\n", SCHEMA)
        self.assertEqual(report.errors, (RowError(2, None, "row has 4 fields, expected 3"),))
        self.assertEqual(report.rows, ())

    def test_too_few_fields_reports_missing_required(self) -> None:
        report = validate_csv_text("id,name,score\n1\n", SCHEMA)
        self.assertEqual(
            report.errors,
            (
                RowError(2, "name", "required value is missing"),
                RowError(2, "score", "required value is missing"),
            ),
        )

    def test_required_empty_cell(self) -> None:
        report = validate_csv_text("id,name,score\n,a,1\n", SCHEMA)
        self.assertEqual(report.errors, (RowError(2, "id", "required value is missing"),))

    def test_whitespace_only_required_cell_is_missing(self) -> None:
        report = validate_csv_text("id,name,score\n1,   ,1\n", SCHEMA)
        self.assertEqual(report.errors, (RowError(2, "name", "required value is missing"),))

    def test_bad_values_reported_per_cell(self) -> None:
        report = validate_csv_text("id,name,score,active\nx,a,nan,maybe\n", SCHEMA)
        self.assertEqual(
            [(e.line, e.column) for e in report.errors],
            [(2, "active"), (2, "id"), (2, "score")],
        )
        self.assertEqual(report.rows, ())

    def test_errors_sorted_by_line_then_column_order(self) -> None:
        text = "id,name,score\nq,,1\n1,a,zz\n,,\n"
        report = validate_csv_text(text, SCHEMA)
        self.assertEqual(
            [(e.line, e.column) for e in report.errors],
            [(2, "id"), (2, "name"), (3, "score"), (4, "id"), (4, "name"), (4, "score")],
        )

    def test_valid_rows_kept_next_to_bad_rows(self) -> None:
        report = validate_csv_text("id,name,score\n1,a,1\nbad,b,2\n3,c,3\n", SCHEMA)
        self.assertEqual([r["id"] for r in report.rows], [1, 3])
        self.assertEqual([e.line for e in report.errors], [3])

    def test_malformed_csv_is_reported_not_raised(self) -> None:
        report = validate_csv_text('id,name,score\n1,"a"x,1\n', SCHEMA)
        self.assertFalse(report.ok)
        self.assertTrue(report.errors[0].message.startswith("malformed CSV"))

    def test_output_is_deterministic(self) -> None:
        text = "id,name,score\n1,a,x\n,b,2\n"
        self.assertEqual(validate_csv_text(text, SCHEMA), validate_csv_text(text, SCHEMA))


class TestValidateCsvTextArguments(unittest.TestCase):
    def test_rejects_non_str_text(self) -> None:
        for text in (None, b"id,name,score\n", 1, ["id"]):
            with self.subTest(text=text):
                with self.assertRaises(TypeError):
                    validate_csv_text(text, SCHEMA)  # type: ignore[arg-type]

    def test_rejects_non_schema(self) -> None:
        for schema in (None, [ColumnSpec("id")], "id"):
            with self.subTest(schema=schema):
                with self.assertRaises(TypeError):
                    validate_csv_text("id\n", schema)  # type: ignore[arg-type]


class TestRowErrorAndReport(unittest.TestCase):
    def test_row_error_orders_by_line_then_column(self) -> None:
        a = RowError(1, "a", "m")
        b = RowError(2, None, "m")
        self.assertLess(a, b)

    def test_row_error_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            RowError(1, None, "m").line = 2  # type: ignore[misc]

    def test_report_ok_property(self) -> None:
        self.assertTrue(ValidationReport().ok)
        self.assertFalse(ValidationReport(errors=(RowError(1, None, "m"),)).ok)


if __name__ == "__main__":
    unittest.main()
