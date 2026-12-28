import dataclasses
import unittest

from repo_ready.d28c_csv_schema_153 import (
    KINDS,
    ColumnSpec,
    RowError,
    SchemaError,
    ValidationReport,
    check_header,
    coerce_value,
    validate_csv_text,
    validate_rows,
)

SCHEMA = (
    ColumnSpec("id", "int"),
    ColumnSpec("name"),
    ColumnSpec("score", "float"),
    ColumnSpec("active", "bool"),
    ColumnSpec("note", "str", required=False),
)
HEADER = ["id", "name", "score", "active", "note"]


class TestColumnSpec(unittest.TestCase):
    def test_defaults(self) -> None:
        spec = ColumnSpec("a")
        self.assertEqual((spec.name, spec.kind, spec.required), ("a", "str", True))

    def test_rejects_bad_name(self) -> None:
        for name in ("", " a", "a ", 1, None, b"a"):
            with self.subTest(name=name):
                with self.assertRaises(SchemaError):
                    ColumnSpec(name)

    def test_rejects_bad_kind(self) -> None:
        for kind in ("date", "", None, 1, ["int"]):
            with self.subTest(kind=kind):
                with self.assertRaises(SchemaError):
                    ColumnSpec("a", kind)

    def test_rejects_non_bool_required(self) -> None:
        for required in (1, 0, "yes", None):
            with self.subTest(required=required):
                with self.assertRaises(SchemaError):
                    ColumnSpec("a", "str", required)

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ColumnSpec("a").name = "b"  # type: ignore[misc]


class TestCoerceValue(unittest.TestCase):
    def test_str_is_unchanged(self) -> None:
        self.assertEqual(coerce_value("  x ", "str"), "  x ")
        self.assertEqual(coerce_value("", "str"), "")

    def test_int_happy_path(self) -> None:
        self.assertEqual(coerce_value("42", "int"), 42)
        self.assertEqual(coerce_value("-7", "int"), -7)
        self.assertEqual(coerce_value("+3", "int"), 3)
        self.assertEqual(coerce_value(" 0 ", "int"), 0)
        self.assertEqual(coerce_value("000012", "int"), 12)

    def test_int_rejects_bad_text(self) -> None:
        for text in ("", "1.5", "1e3", "abc", "1_000", "--1", "0x10", "\u0661"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    coerce_value(text, "int")

    def test_int_accepts_large_values(self) -> None:
        big = "9" * 400
        self.assertEqual(coerce_value(big, "int"), int(big))

    def test_int_rejects_digit_count_over_interpreter_limit(self) -> None:
        with self.assertRaisesRegex(ValueError, "not an integer"):
            coerce_value("9" * 5000, "int")

    def test_float_happy_path(self) -> None:
        self.assertEqual(coerce_value("1.5", "float"), 1.5)
        self.assertEqual(coerce_value("-0.25", "float"), -0.25)
        self.assertEqual(coerce_value("3", "float"), 3.0)
        self.assertEqual(coerce_value("1e3", "float"), 1000.0)

    def test_float_rejects_non_finite_and_bad_text(self) -> None:
        for text in ("nan", "inf", "-inf", "Infinity", "1e999", "", "abc", "1,5"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    coerce_value(text, "float")

    def test_bool_happy_path(self) -> None:
        for text in ("true", "TRUE", "Yes", "1", " no ", "False", "0"):
            with self.subTest(text=text):
                self.assertIs(coerce_value(text, "bool"), text.strip().lower() in ("true", "yes", "1"))

    def test_bool_rejects_other_words(self) -> None:
        for text in ("", "on", "2", "t", "y"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    coerce_value(text, "bool")

    def test_rejects_non_string_text(self) -> None:
        for text in (1, 1.0, None, True, b"1", ["1"]):
            with self.subTest(text=text):
                with self.assertRaises(SchemaError):
                    coerce_value(text, "int")

    def test_rejects_unknown_kind(self) -> None:
        for kind in ("date", None, 1, ["int"], ("int",)):
            with self.subTest(kind=kind):
                with self.assertRaises(SchemaError):
                    coerce_value("1", kind)

    def test_kinds_constant(self) -> None:
        self.assertEqual(KINDS, ("str", "int", "float", "bool"))


class TestCheckHeader(unittest.TestCase):
    def test_valid_header_has_no_problems(self) -> None:
        self.assertEqual(check_header(HEADER, SCHEMA), ())

    def test_extra_columns_are_allowed(self) -> None:
        self.assertEqual(check_header(HEADER + ["extra"], SCHEMA), ())

    def test_missing_required_columns_in_schema_order(self) -> None:
        problems = check_header(["score", "id"], SCHEMA)
        self.assertEqual(
            problems,
            ("missing required column: 'name'", "missing required column: 'active'"),
        )

    def test_missing_optional_column_is_fine(self) -> None:
        self.assertEqual(check_header(["id", "name", "score", "active"], SCHEMA), ())

    def test_duplicate_columns_reported_once_in_header_order(self) -> None:
        problems = check_header(["id", "name", "id", "name", "name"], SCHEMA[:2])
        self.assertEqual(
            problems,
            ("duplicate header column: 'id'", "duplicate header column: 'name'"),
        )

    def test_header_case_is_significant(self) -> None:
        problems = check_header(["ID", "name"], (ColumnSpec("id"),))
        self.assertEqual(problems, ("missing required column: 'id'",))

    def test_rejects_empty_header(self) -> None:
        with self.assertRaises(SchemaError):
            check_header([], SCHEMA)

    def test_rejects_bad_header_types(self) -> None:
        for header in ("id,name", None, ["id", 1], [None], [b"id"], {"id": 1}):
            with self.subTest(header=header):
                with self.assertRaises(SchemaError):
                    check_header(header, SCHEMA)

    def test_rejects_bad_schema(self) -> None:
        for schema in ([], None, "id", [("id",)], [ColumnSpec("a"), ColumnSpec("a")], [1]):
            with self.subTest(schema=schema):
                with self.assertRaises(SchemaError):
                    check_header(HEADER, schema)


class TestValidateRows(unittest.TestCase):
    def test_all_rows_valid(self) -> None:
        rows = [
            ["1", "ann", "2.5", "true", "hi"],
            ["2", "bob", "-1", "no", ""],
        ]
        report = validate_rows(HEADER, rows, SCHEMA)
        self.assertIsInstance(report, ValidationReport)
        self.assertTrue(report.ok)
        self.assertEqual(report.errors, ())
        self.assertEqual(
            report.valid_rows,
            (
                {"id": 1, "name": "ann", "score": 2.5, "active": True, "note": "hi"},
                {"id": 2, "name": "bob", "score": -1.0, "active": False, "note": None},
            ),
        )

    def test_valid_rows_keep_schema_order(self) -> None:
        reordered = ["active", "score", "name", "id"]
        report = validate_rows(reordered, [["yes", "1.0", "x", "9"]], SCHEMA[:4])
        self.assertEqual(list(report.valid_rows[0]), ["id", "name", "score", "active"])

    def test_empty_rows_is_ok(self) -> None:
        report = validate_rows(HEADER, [], SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.valid_rows, ())

    def test_missing_optional_column_is_absent_from_records(self) -> None:
        report = validate_rows(["id", "name", "score", "active"], [["1", "a", "1", "0"]], SCHEMA)
        self.assertEqual(report.valid_rows, ({"id": 1, "name": "a", "score": 1.0, "active": False},))

    def test_wrong_field_count(self) -> None:
        rows = [["1", "a", "1", "0", ""], ["2", "b"], ["3", "c", "1", "0", "", "extra"]]
        report = validate_rows(HEADER, rows, SCHEMA)
        self.assertEqual(
            report.errors,
            (
                RowError(2, None, "expected 5 fields, got 2"),
                RowError(3, None, "expected 5 fields, got 6"),
            ),
        )
        self.assertEqual(len(report.valid_rows), 1)

    def test_empty_required_value(self) -> None:
        report = validate_rows(HEADER, [["1", "", "1", "0", ""]], SCHEMA)
        self.assertEqual(report.errors, (RowError(1, "name", "required value is empty"),))

    def test_bad_cell_values_reported_per_column(self) -> None:
        rows = [["x", "a", "nan", "maybe", ""]]
        report = validate_rows(HEADER, rows, SCHEMA)
        self.assertEqual([e.column for e in report.errors], ["id", "score", "active"])
        self.assertTrue(all(e.row_number == 1 for e in report.errors))
        self.assertEqual(report.valid_rows, ())

    def test_errors_sorted_by_row_then_column(self) -> None:
        rows = [
            ["bad", "a", "1", "x", ""],
            ["1", "", "bad", "0", ""],
            ["2", "b", "1", "0", ""],
            ["", "", "1", "0"],
        ]
        report = validate_rows(HEADER, rows, SCHEMA)
        self.assertEqual(
            [(e.row_number, e.column) for e in report.errors],
            [(1, "id"), (1, "active"), (2, "name"), (2, "score"), (4, None)],
        )

    def test_optional_empty_is_none_not_error(self) -> None:
        report = validate_rows(HEADER, [["1", "a", "1", "1", ""]], SCHEMA)
        self.assertTrue(report.ok)
        self.assertIsNone(report.valid_rows[0]["note"])

    def test_row_with_error_excluded_from_valid_rows(self) -> None:
        rows = [["1", "a", "1", "1", ""], ["oops", "b", "1", "1", ""]]
        report = validate_rows(HEADER, rows, SCHEMA)
        self.assertEqual(len(report.valid_rows), 1)
        self.assertEqual(report.valid_rows[0]["id"], 1)
        self.assertEqual([e.row_number for e in report.errors], [2])

    def test_row_error_is_frozen(self) -> None:
        err = RowError(1, "a", "m")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            err.row_number = 2  # type: ignore[misc]

    def test_bad_header_raises_schema_error(self) -> None:
        with self.assertRaises(SchemaError):
            validate_rows(["id"], [], SCHEMA)
        with self.assertRaises(SchemaError):
            validate_rows(["id", "id"], [], (ColumnSpec("id"),))

    def test_rejects_bad_rows_argument(self) -> None:
        for rows in ("1,2", None, {"a": 1}, 5):
            with self.subTest(rows=rows):
                with self.assertRaises(SchemaError):
                    validate_rows(HEADER, rows, SCHEMA)

    def test_rejects_bad_row_items(self) -> None:
        for row in ("abc", None, 5, {"a": 1}):
            with self.subTest(row=row):
                with self.assertRaises(SchemaError):
                    validate_rows(HEADER, [row], SCHEMA)

    def test_rejects_non_string_cells_even_in_wrong_length_rows(self) -> None:
        with self.assertRaises(SchemaError):
            validate_rows(HEADER, [["1", ["a"]]], SCHEMA)
        with self.assertRaises(SchemaError):
            validate_rows(HEADER, [["1", "a", "1", "0", "", None]], SCHEMA)

    def test_rejects_non_string_header_with_valid_rows(self) -> None:
        with self.assertRaises(SchemaError):
            validate_rows(["id", 2], [], (ColumnSpec("id"),))


class TestValidateCsvText(unittest.TestCase):
    def test_happy_path(self) -> None:
        text = "id,name,score,active,note\r\n1,ann,2.5,true,hi\r\n"
        report = validate_csv_text(text, SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.valid_rows[0]["name"], "ann")

    def test_quoted_fields_and_embedded_commas(self) -> None:
        text = 'id,name,score,active\n1,"Smith, J",1.0,0\n'
        report = validate_csv_text(text, SCHEMA[:4])
        self.assertEqual(report.valid_rows[0]["name"], "Smith, J")

    def test_blank_lines_are_skipped_and_not_counted(self) -> None:
        text = "id,name,score,active\n\n1,a,1,1\n\n2,b,1,1\n"
        report = validate_csv_text(text, SCHEMA[:4])
        self.assertEqual(len(report.valid_rows), 2)
        self.assertTrue(report.ok)

    def test_header_only_is_valid_with_no_rows(self) -> None:
        report = validate_csv_text("id,name,score,active\n", SCHEMA[:4])
        self.assertTrue(report.ok)
        self.assertEqual(report.valid_rows, ())

    def test_row_numbers_count_data_rows(self) -> None:
        text = "id,name,score,active\n1,a,1,1\nbad,b,1,1\n"
        report = validate_csv_text(text, SCHEMA[:4])
        self.assertEqual(report.errors, (RowError(2, "id", "not an integer: 'bad'"),))

    def test_empty_text_raises(self) -> None:
        for text in ("", "\n", "\n\n"):
            with self.subTest(text=text):
                with self.assertRaises(SchemaError):
                    validate_csv_text(text, SCHEMA)

    def test_missing_required_header_raises(self) -> None:
        with self.assertRaises(SchemaError):
            validate_csv_text("id,name\n1,a\n", SCHEMA)

    def test_malformed_csv_raises(self) -> None:
        with self.assertRaises(SchemaError):
            validate_csv_text('id,name\n1,"unterminated\n', (ColumnSpec("id"),))

    def test_rejects_non_string_text(self) -> None:
        for text in (None, b"id\n1\n", 5, ["id"]):
            with self.subTest(text=text):
                with self.assertRaises(SchemaError):
                    validate_csv_text(text, (ColumnSpec("id"),))

    def test_rejects_bad_schema(self) -> None:
        for schema in ((), None, [ColumnSpec("a"), ColumnSpec("a")]):
            with self.subTest(schema=schema):
                with self.assertRaises(SchemaError):
                    validate_csv_text("a\n1\n", schema)


if __name__ == "__main__":
    unittest.main()
