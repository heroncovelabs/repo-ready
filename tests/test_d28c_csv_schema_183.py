import dataclasses
import unittest
from datetime import date

from repo_ready.d28c_csv_schema_183 import (
    COLUMN_TYPES,
    ColumnSpec,
    CsvRow,
    CsvSchema,
    CsvValidationReport,
    RowError,
    coerce_value,
    validate_csv_text,
    validate_header,
)

SCHEMA = CsvSchema(
    (
        ColumnSpec("id", "int"),
        ColumnSpec("name"),
        ColumnSpec("price", "float"),
        ColumnSpec("active", "bool"),
        ColumnSpec("since", "date", required=False),
    )
)


def cols(*specs: ColumnSpec) -> CsvSchema:
    return CsvSchema(specs)


class TestColumnSpec(unittest.TestCase):
    def test_defaults(self) -> None:
        spec = ColumnSpec("a")
        self.assertEqual((spec.type, spec.required), ("str", True))

    def test_rejects_bad_name(self) -> None:
        for bad in (None, 1, "", " a", "a "):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                ColumnSpec(bad)

    def test_rejects_unknown_type(self) -> None:
        with self.assertRaises(ValueError):
            ColumnSpec("a", "decimal")

    def test_rejects_non_str_type(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec("a", ["int"])  # type: ignore[arg-type]

    def test_rejects_non_bool_required(self) -> None:
        for bad in (1, 0, "yes", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                ColumnSpec("a", required=bad)  # type: ignore[arg-type]

    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ColumnSpec("a").name = "b"  # type: ignore[misc]


class TestCsvSchema(unittest.TestCase):
    def test_names_in_order(self) -> None:
        self.assertEqual(SCHEMA.names, ("id", "name", "price", "active", "since"))

    def test_accepts_list_and_stores_tuple(self) -> None:
        schema = CsvSchema([ColumnSpec("a")])  # type: ignore[arg-type]
        self.assertIsInstance(schema.columns, tuple)

    def test_rejects_empty_columns(self) -> None:
        with self.assertRaises(ValueError):
            CsvSchema(())

    def test_rejects_string_columns(self) -> None:
        with self.assertRaises(TypeError):
            CsvSchema("abc")  # type: ignore[arg-type]

    def test_rejects_non_spec_entries(self) -> None:
        with self.assertRaises(TypeError):
            CsvSchema((ColumnSpec("a"), "b"))  # type: ignore[arg-type]

    def test_rejects_duplicate_names(self) -> None:
        with self.assertRaises(ValueError):
            CsvSchema((ColumnSpec("a"), ColumnSpec("a", "int")))

    def test_rejects_non_bool_allow_extra(self) -> None:
        with self.assertRaises(TypeError):
            CsvSchema((ColumnSpec("a"),), allow_extra=0)  # type: ignore[arg-type]


class TestCoerceValue(unittest.TestCase):
    def test_str_is_stripped(self) -> None:
        self.assertEqual(coerce_value("  hi there ", "str"), "hi there")

    def test_int_happy_and_signs(self) -> None:
        self.assertEqual(coerce_value(" 42 ", "int"), 42)
        self.assertEqual(coerce_value("+7", "int"), 7)
        self.assertEqual(coerce_value("-0", "int"), 0)

    def test_int_boundary_huge_value_is_exact(self) -> None:
        big = "9" * 400
        self.assertEqual(coerce_value(big, "int"), int(big))

    def test_int_rejects_malformed(self) -> None:
        for bad in ("1.0", "1e3", "0x10", "1_000", "12a", "--1", "\u0661"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                coerce_value(bad, "int")

    def test_float_happy(self) -> None:
        self.assertEqual(coerce_value("3.5", "float"), 3.5)
        self.assertEqual(coerce_value("-.5", "float"), -0.5)
        self.assertEqual(coerce_value("2e3", "float"), 2000.0)
        self.assertEqual(coerce_value("7", "float"), 7.0)

    def test_float_rejects_non_finite_and_overflow(self) -> None:
        for bad in ("nan", "inf", "-Infinity", "1e400", "1e99999999999999999999999"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                coerce_value(bad, "float")

    def test_float_rejects_malformed(self) -> None:
        for bad in ("1,5", "", "1.2.3", "e5", "1_0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                coerce_value(bad, "float")

    def test_bool_words(self) -> None:
        for raw in ("true", "YES", "1", " True "):
            with self.subTest(raw=raw):
                self.assertIs(coerce_value(raw, "bool"), True)
        for raw in ("false", "No", "0"):
            with self.subTest(raw=raw):
                self.assertIs(coerce_value(raw, "bool"), False)

    def test_bool_rejects_other(self) -> None:
        for bad in ("2", "t", "on", "maybe"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                coerce_value(bad, "bool")

    def test_date_happy_and_boundaries(self) -> None:
        self.assertEqual(coerce_value("2024-02-29", "date"), date(2024, 2, 29))
        self.assertEqual(coerce_value("0001-01-01", "date"), date(1, 1, 1))
        self.assertEqual(coerce_value("9999-12-31", "date"), date(9999, 12, 31))

    def test_date_rejects_invalid(self) -> None:
        for bad in ("2023-02-29", "2024-13-01", "2024/01/01", "20240101", "2024-1-01", "0000-01-01"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                coerce_value(bad, "date")

    def test_empty_value_rejected(self) -> None:
        with self.assertRaises(ValueError):
            coerce_value("   ", "str")

    def test_unknown_type_name(self) -> None:
        with self.assertRaises(ValueError):
            coerce_value("1", "decimal")

    def test_wrong_argument_types(self) -> None:
        with self.assertRaises(TypeError):
            coerce_value(1, "int")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            coerce_value(b"1", "int")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            coerce_value("1", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            coerce_value("1", ["int"])  # type: ignore[arg-type]

    def test_column_types_constant(self) -> None:
        self.assertEqual(COLUMN_TYPES, ("str", "int", "float", "bool", "date"))


class TestValidateHeader(unittest.TestCase):
    def test_exact_match_ok(self) -> None:
        self.assertEqual(
            validate_header(["id", "name", "price", "active"], SCHEMA), ()
        )

    def test_optional_may_be_absent(self) -> None:
        self.assertEqual(validate_header(["id", "name", "price", "active"], SCHEMA), ())

    def test_missing_required(self) -> None:
        self.assertEqual(
            validate_header(["name"], SCHEMA),
            (
                "missing required column 'id'",
                "missing required column 'price'",
                "missing required column 'active'",
            ),
        )

    def test_case_sensitive(self) -> None:
        problems = validate_header(["ID", "name", "price", "active"], SCHEMA)
        self.assertIn("missing required column 'id'", problems)
        self.assertIn("unknown column 'ID'", problems)

    def test_duplicate_reported_once(self) -> None:
        problems = validate_header(["id", "id", "name", "price", "active"], SCHEMA)
        self.assertEqual(problems, ("duplicate column 'id'",))

    def test_unknown_column_rejected_unless_allowed(self) -> None:
        header = ["id", "name", "price", "active", "extra"]
        self.assertEqual(validate_header(header, SCHEMA), ("unknown column 'extra'",))
        lenient = CsvSchema(SCHEMA.columns, allow_extra=True)
        self.assertEqual(validate_header(header, lenient), ())

    def test_empty_header(self) -> None:
        self.assertEqual(len(validate_header([], SCHEMA)), 4)

    def test_rejects_bad_header_types(self) -> None:
        with self.assertRaises(TypeError):
            validate_header("id,name", SCHEMA)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_header(None, SCHEMA)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_header(["id", ["nested"]], SCHEMA)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            validate_header(["id"], None)  # type: ignore[arg-type]


class TestValidateCsvText(unittest.TestCase):
    GOOD = (
        "id,name,price,active,since\n"
        "1,apple,1.5,yes,2024-01-02\n"
        "2,  pear ,2,false,\n"
    )

    def test_happy_path(self) -> None:
        report = validate_csv_text(self.GOOD, SCHEMA)
        self.assertIsInstance(report, CsvValidationReport)
        self.assertTrue(report.ok)
        self.assertEqual(report.header, ("id", "name", "price", "active", "since"))
        self.assertEqual(report.data_rows, 2)
        self.assertEqual(report.errors, ())
        first, second = report.rows
        self.assertEqual(first.line, 2)
        self.assertEqual(
            dict(first.values),
            {"id": 1, "name": "apple", "price": 1.5, "active": True, "since": date(2024, 1, 2)},
        )
        self.assertEqual(second.line, 3)
        self.assertEqual(second.values["name"], "pear")
        self.assertIsNone(second.values["since"])

    def test_values_in_schema_order(self) -> None:
        report = validate_csv_text("active,name,id,price\ntrue,x,3,0.5\n", CsvSchema(SCHEMA.columns[:4]))
        self.assertEqual(list(report.rows[0].values), ["id", "name", "price", "active"])

    def test_absent_optional_column_is_none(self) -> None:
        report = validate_csv_text("id,name,price,active\n1,a,1,0\n", SCHEMA)
        self.assertTrue(report.ok)
        self.assertIsNone(report.rows[0].values["since"])

    def test_extra_columns_ignored_when_allowed(self) -> None:
        schema = CsvSchema(SCHEMA.columns[:1], allow_extra=True)
        report = validate_csv_text("note,id\nhello,5\n", schema)
        self.assertTrue(report.ok)
        self.assertEqual(dict(report.rows[0].values), {"id": 5})

    def test_empty_text_is_header_error(self) -> None:
        report = validate_csv_text("", SCHEMA)
        self.assertFalse(report.ok)
        self.assertEqual(report.header, ())
        self.assertEqual(report.rows, ())
        self.assertEqual(report.data_rows, 0)
        self.assertEqual(report.header_errors, ("missing header row",))

    def test_header_only_is_ok_with_no_rows(self) -> None:
        report = validate_csv_text("id,name,price,active\n", SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.rows, ())
        self.assertEqual(report.data_rows, 0)

    def test_blank_lines_ignored(self) -> None:
        report = validate_csv_text("\n\nid,name,price,active\n\n1,a,1,1\n\n", SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.data_rows, 1)
        self.assertEqual(report.rows[0].line, 5)

    def test_invalid_header_skips_rows(self) -> None:
        report = validate_csv_text("name\nx\n", SCHEMA)
        self.assertFalse(report.ok)
        self.assertEqual(report.rows, ())
        self.assertEqual(report.errors, ())
        self.assertEqual(report.data_rows, 0)
        self.assertIn("missing required column 'id'", report.header_errors)

    def test_field_count_mismatch(self) -> None:
        report = validate_csv_text("id,name,price,active\n1,a,1\n1,a,1,1,9\n", SCHEMA)
        self.assertEqual(
            report.errors,
            (
                RowError(2, None, "expected 4 fields, found 3"),
                RowError(3, None, "expected 4 fields, found 5"),
            ),
        )
        self.assertEqual(report.data_rows, 2)
        self.assertEqual(report.rows, ())

    def test_missing_required_value(self) -> None:
        report = validate_csv_text("id,name,price,active\n1, ,1,1\n", SCHEMA)
        self.assertEqual(report.errors, (RowError(2, "name", "missing required value"),))

    def test_bad_cell_reports_column(self) -> None:
        report = validate_csv_text("id,name,price,active\nx,a,nan,maybe\n", SCHEMA)
        self.assertEqual(
            report.errors,
            (
                RowError(2, "id", "invalid int 'x'"),
                RowError(2, "price", "invalid float 'nan'"),
                RowError(2, "active", "invalid bool 'maybe'"),
            ),
        )

    def test_errors_sorted_by_line_then_column(self) -> None:
        text = "id,name,price,active\n2,a,1,zzz\nbad,,1,1\n"
        report = validate_csv_text(text, SCHEMA)
        self.assertEqual([(e.line, e.column) for e in report.errors],
                         [(2, "active"), (3, "id"), (3, "name")])

    def test_valid_and_invalid_rows_mixed(self) -> None:
        text = "id,name,price,active\n1,a,1,1\nq,b,1,1\n3,c,1,0\n"
        report = validate_csv_text(text, SCHEMA)
        self.assertFalse(report.ok)
        self.assertEqual([r.line for r in report.rows], [2, 4])
        self.assertEqual([e.line for e in report.errors], [3])
        self.assertEqual(report.data_rows, 3)

    def test_quoted_multiline_record_reports_start_line(self) -> None:
        text = 'id,name,price,active\n1,"line one\nline two",1,1\n2,b,x,1\n'
        report = validate_csv_text(text, SCHEMA)
        self.assertEqual(report.rows[0].values["name"], "line one\nline two")
        self.assertEqual(report.rows[0].line, 2)
        self.assertEqual(report.errors, (RowError(4, "price", "invalid float 'x'"),))

    def test_malformed_csv_record_is_row_error(self) -> None:
        report = validate_csv_text('id,name,price,active\n1,"abc\n', SCHEMA)
        self.assertFalse(report.ok)
        self.assertEqual(len(report.errors), 1)
        self.assertIsNone(report.errors[0].column)
        self.assertTrue(report.errors[0].message.startswith("malformed CSV record"))

    def test_nul_byte_is_reported_not_raised(self) -> None:
        report = validate_csv_text("id,name,price,active\n1,a\x00,1,1\n", SCHEMA)
        self.assertIsInstance(report, CsvValidationReport)

    def test_report_is_deterministic(self) -> None:
        text = "id,name,price,active\nx,,nan,1\n1,a,1,1\n"
        self.assertEqual(validate_csv_text(text, SCHEMA), validate_csv_text(text, SCHEMA))

    def test_report_and_rows_are_frozen(self) -> None:
        report = validate_csv_text(self.GOOD, SCHEMA)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.data_rows = 9  # type: ignore[misc]
        self.assertIsInstance(report.rows[0], CsvRow)

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            validate_csv_text(None, SCHEMA)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_csv_text(b"id\n1\n", SCHEMA)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_csv_text("id\n", [ColumnSpec("id")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_csv_text("id\n", None)  # type: ignore[arg-type]

    def test_ok_property_false_on_header_error_only(self) -> None:
        report = validate_csv_text("name\n", SCHEMA)
        self.assertFalse(report.ok)
        self.assertEqual(report.errors, ())


if __name__ == "__main__":
    unittest.main()
