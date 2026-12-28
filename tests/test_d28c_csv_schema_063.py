import dataclasses
import unittest

from repo_ready.d28c_csv_schema_063 import (
    KINDS,
    ColumnSpec,
    CsvRecord,
    CsvRowError,
    CsvValidationReport,
    coerce_value,
    validate_csv_text,
)

SCHEMA = (
    ColumnSpec("name"),
    ColumnSpec("count", kind="int"),
    ColumnSpec("score", kind="float", required=False),
    ColumnSpec("active", kind="bool", required=False),
)


class TestColumnSpec(unittest.TestCase):
    def test_defaults_and_strip(self) -> None:
        spec = ColumnSpec("  name ")
        self.assertEqual((spec.name, spec.kind, spec.required), ("name", "str", True))

    def test_rejects_non_str_name(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec(3)  # type: ignore[arg-type]

    def test_rejects_blank_name(self) -> None:
        with self.assertRaises(ValueError):
            ColumnSpec("   ")

    def test_rejects_non_str_kind(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec("a", kind=1)  # type: ignore[arg-type]

    def test_rejects_unknown_kind(self) -> None:
        with self.assertRaises(ValueError):
            ColumnSpec("a", kind="date")

    def test_rejects_non_bool_required(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec("a", required=1)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ColumnSpec("a").name = "b"  # type: ignore[misc]


class TestCoerceValue(unittest.TestCase):
    def test_str_is_unchanged(self) -> None:
        self.assertEqual(coerce_value(" x ", "str"), " x ")

    def test_int_accepts_sign_and_padding(self) -> None:
        self.assertEqual(coerce_value(" -42 ", "int"), -42)
        self.assertEqual(coerce_value("+7", "int"), 7)

    def test_int_rejects_non_integers(self) -> None:
        for raw in ("1.5", "1_000", "", "abc", "1e3", "0x10"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                coerce_value(raw, "int")

    def test_int_huge_value_is_exact(self) -> None:
        big = "9" * 200
        self.assertEqual(coerce_value(big, "int"), int(big))

    def test_float_accepts_decimal_and_exponent(self) -> None:
        self.assertEqual(coerce_value("1.5", "float"), 1.5)
        self.assertEqual(coerce_value("-.5", "float"), -0.5)
        self.assertEqual(coerce_value("2e3", "float"), 2000.0)

    def test_float_rejects_non_finite_and_malformed(self) -> None:
        for raw in ("nan", "inf", "-Infinity", "1e400", "abc", "1,5", "--1"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                coerce_value(raw, "float")

    def test_bool_words(self) -> None:
        for raw in ("true", "TRUE", "yes", "1", " Yes "):
            with self.subTest(raw=raw):
                self.assertIs(coerce_value(raw, "bool"), True)
        for raw in ("false", "No", "0"):
            with self.subTest(raw=raw):
                self.assertIs(coerce_value(raw, "bool"), False)

    def test_bool_rejects_other_words(self) -> None:
        for raw in ("maybe", "2", "", "tru"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                coerce_value(raw, "bool")

    def test_wrong_argument_types(self) -> None:
        with self.assertRaises(TypeError):
            coerce_value(1, "int")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            coerce_value("1", 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            coerce_value("1", "date")

    def test_kinds_constant(self) -> None:
        self.assertEqual(KINDS, ("str", "int", "float", "bool"))


class TestValidateHappyPath(unittest.TestCase):
    def test_valid_rows_are_coerced(self) -> None:
        text = "name,count,score,active\nalpha,3,1.5,yes\nbeta,0,,\n"
        report = validate_csv_text(text, SCHEMA)
        self.assertIsInstance(report, CsvValidationReport)
        self.assertTrue(report.ok)
        self.assertEqual(report.columns, ("name", "count", "score", "active"))
        self.assertEqual(
            report.records,
            (
                CsvRecord(2, {"name": "alpha", "count": 3, "score": 1.5, "active": True}),
                CsvRecord(3, {"name": "beta", "count": 0, "score": None, "active": None}),
            ),
        )
        self.assertEqual(report.errors, ())

    def test_header_names_are_stripped(self) -> None:
        report = validate_csv_text(" name , count \nx,1\n", SCHEMA[:2])
        self.assertEqual(report.columns, ("name", "count"))
        self.assertEqual(report.records[0].values, {"name": "x", "count": 1})

    def test_extra_columns_are_ignored(self) -> None:
        report = validate_csv_text("name,count,extra\nx,1,zzz\n", SCHEMA[:2])
        self.assertTrue(report.ok)
        self.assertEqual(report.records[0].values, {"name": "x", "count": 1})

    def test_optional_column_missing_from_header_is_none(self) -> None:
        report = validate_csv_text("name,count\nx,1\n", SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(
            report.records[0].values,
            {"name": "x", "count": 1, "score": None, "active": None},
        )

    def test_custom_delimiter_and_quoted_fields(self) -> None:
        report = validate_csv_text('name;count\n"a;b";2\n', SCHEMA[:2], delimiter=";")
        self.assertEqual(report.records[0].values, {"name": "a;b", "count": 2})

    def test_crlf_and_blank_lines_are_skipped(self) -> None:
        report = validate_csv_text("name,count\r\n\r\nx,1\r\n   \r\ny,2\r\n", SCHEMA[:2])
        self.assertEqual([r.line for r in report.records], [3, 5])

    def test_records_keep_input_order(self) -> None:
        report = validate_csv_text("name,count\nz,1\na,2\n", SCHEMA[:2])
        self.assertEqual([r.values["name"] for r in report.records], ["z", "a"])

    def test_report_is_frozen(self) -> None:
        report = validate_csv_text("name,count\n", SCHEMA[:2])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.columns = ()  # type: ignore[misc]


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_empty_text_reports_missing_header(self) -> None:
        report = validate_csv_text("", SCHEMA)
        self.assertFalse(report.ok)
        self.assertEqual(report.columns, ())
        self.assertEqual(report.errors, (CsvRowError(1, None, "missing header row"),))

    def test_only_blank_lines_reports_missing_header(self) -> None:
        report = validate_csv_text("\n\n  \n", SCHEMA)
        self.assertEqual(report.errors, (CsvRowError(1, None, "missing header row"),))

    def test_header_only_is_valid_with_no_records(self) -> None:
        report = validate_csv_text("name,count\n", SCHEMA[:2])
        self.assertTrue(report.ok)
        self.assertEqual(report.records, ())

    def test_empty_schema_accepts_any_rows(self) -> None:
        report = validate_csv_text("a,b\n1,2\n", ())
        self.assertTrue(report.ok)
        self.assertEqual(report.records[0].values, {})

    def test_blank_header_name_is_error_even_without_schema(self) -> None:
        report = validate_csv_text(",b\n1,2\n", ())
        self.assertEqual(report.errors, (CsvRowError(1, None, "blank header name"),))

    def test_empty_required_value_is_error(self) -> None:
        report = validate_csv_text("name,count\n ,1\n", SCHEMA[:2])
        self.assertEqual(
            report.errors, (CsvRowError(2, "name", "required value is empty"),)
        )
        self.assertEqual(report.records, ())

    def test_huge_int_is_accepted_exactly(self) -> None:
        big = "1" + "0" * 100
        report = validate_csv_text(f"name,count\nx,{big}\n", SCHEMA[:2])
        self.assertEqual(report.records[0].values["count"], int(big))

    def test_overflowing_float_is_error_not_exception(self) -> None:
        report = validate_csv_text("name,score,count\nx,1e999,1\n", SCHEMA)
        self.assertEqual(len(report.errors), 1)
        self.assertEqual(report.errors[0].column, "score")


class TestRowErrors(unittest.TestCase):
    def test_wrong_field_count_is_record_error(self) -> None:
        report = validate_csv_text("name,count\nx\nx,1,2\ny,2\n", SCHEMA[:2])
        self.assertEqual(
            report.errors,
            (
                CsvRowError(2, None, "expected 2 fields, got 1"),
                CsvRowError(3, None, "expected 2 fields, got 3"),
            ),
        )
        self.assertEqual([r.values["name"] for r in report.records], ["y"])

    def test_bad_coercion_names_line_and_column(self) -> None:
        report = validate_csv_text("name,count\nx,abc\ny,2\n", SCHEMA[:2])
        self.assertEqual(len(report.errors), 1)
        error = report.errors[0]
        self.assertEqual((error.line, error.column), (2, "count"))
        self.assertIn("not an integer", error.message)

    def test_multiple_errors_on_one_row_are_all_reported(self) -> None:
        report = validate_csv_text("name,count,active\n,x,maybe\n", SCHEMA[:2] + (ColumnSpec("active", kind="bool"),))
        self.assertEqual(
            [(e.line, e.column) for e in report.errors],
            [(2, "name"), (2, "count"), (2, "active")],
        )
        self.assertEqual(report.records, ())

    def test_invalid_row_is_excluded_but_valid_rows_kept(self) -> None:
        report = validate_csv_text("name,count\na,1\nb,x\nc,3\n", SCHEMA[:2])
        self.assertEqual([r.line for r in report.records], [2, 4])
        self.assertEqual([e.line for e in report.errors], [3])

    def test_malformed_quoting_is_reported_not_raised(self) -> None:
        report = validate_csv_text('name,count\nx,"1"z\n', SCHEMA[:2])
        self.assertFalse(report.ok)
        self.assertTrue(report.errors[0].message.startswith("malformed CSV"))

    def test_errors_sorted_by_line_then_column(self) -> None:
        text = "name,count\n,x\nq\n"
        report = validate_csv_text(text, SCHEMA[:2])
        self.assertEqual(
            report.errors,
            (
                CsvRowError(2, "name", "required value is empty"),
                CsvRowError(2, "count", "not an integer: 'x'"),
                CsvRowError(3, None, "expected 2 fields, got 1"),
            ),
        )


class TestHeaderErrors(unittest.TestCase):
    def test_missing_required_column(self) -> None:
        report = validate_csv_text("name\nx\n", SCHEMA[:2])
        self.assertEqual(
            report.errors, (CsvRowError(1, "count", "missing required column"),)
        )
        self.assertEqual(report.records, ())

    def test_missing_multiple_required_columns_sorted_by_schema(self) -> None:
        report = validate_csv_text("other\n", SCHEMA[:2])
        self.assertEqual(
            [e.column for e in report.errors], ["name", "count"]
        )

    def test_duplicate_header_name(self) -> None:
        report = validate_csv_text("name,name,count\nx,y,1\n", SCHEMA[:2])
        self.assertIn(CsvRowError(1, "name", "duplicate header name"), report.errors)
        self.assertEqual(report.records, ())

    def test_blank_header_name(self) -> None:
        report = validate_csv_text("name, ,count\nx,y,1\n", SCHEMA[:2])
        self.assertIn(CsvRowError(1, None, "blank header name"), report.errors)

    def test_header_with_padding_duplicate_detected(self) -> None:
        report = validate_csv_text("name, name \nx,y\n", SCHEMA[:1])
        self.assertEqual(report.errors, (CsvRowError(1, "name", "duplicate header name"),))

    def test_optional_missing_column_is_not_header_error(self) -> None:
        report = validate_csv_text("name,count\n", SCHEMA)
        self.assertTrue(report.ok)

    def test_header_error_still_reports_required_missing_in_order(self) -> None:
        report = validate_csv_text("count,count\n1,1\n", SCHEMA[:2])
        self.assertEqual(
            report.errors,
            (
                CsvRowError(1, "count", "duplicate header name"),
                CsvRowError(1, "name", "missing required column"),
            ),
        )


class TestDeterminismAndArgumentValidation(unittest.TestCase):
    def test_same_input_gives_equal_reports(self) -> None:
        text = "name,count\na,x\nb,1\n,2\n"
        self.assertEqual(
            validate_csv_text(text, SCHEMA[:2]),
            validate_csv_text(text, SCHEMA[:2]),
        )

    def test_text_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            validate_csv_text(b"name\n", SCHEMA[:1])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_csv_text(None, SCHEMA[:1])  # type: ignore[arg-type]

    def test_schema_must_be_sequence_of_specs(self) -> None:
        with self.assertRaises(TypeError):
            validate_csv_text("name\n", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_csv_text("name\n", "name")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_csv_text("name\n", ["name"])  # type: ignore[list-item]

    def test_duplicate_schema_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_csv_text("a\n1\n", (ColumnSpec("a"), ColumnSpec("a")))

    def test_empty_list_schema_accepted_as_sequence(self) -> None:
        report = validate_csv_text("a\n", [])
        self.assertTrue(report.ok)

    def test_delimiter_validation(self) -> None:
        for bad in ("", ",,", "\n", "\r", '"', None, 1):
            with self.subTest(delimiter=bad), self.assertRaises((TypeError, ValueError)):
                validate_csv_text("name\n", SCHEMA[:1], delimiter=bad)  # type: ignore[arg-type]

    def test_csv_record_and_error_are_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            CsvRowError(1, None, "x").line = 2  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            CsvRecord(1).line = 2  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
