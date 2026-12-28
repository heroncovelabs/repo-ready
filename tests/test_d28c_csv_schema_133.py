import unittest

from repo_ready.d28c_csv_schema_133 import (
    COLUMN_TYPES,
    ColumnSpec,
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
        ColumnSpec("score", "float"),
        ColumnSpec("active", "bool"),
        ColumnSpec("note", "str", required=False),
    )
)
HEADER = "id,name,score,active,note"


class TestColumnSpec(unittest.TestCase):
    def test_defaults(self) -> None:
        spec = ColumnSpec("a")
        self.assertEqual((spec.type, spec.required), ("str", True))

    def test_rejects_bad_name(self) -> None:
        for name in ("", " a", "a "):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    ColumnSpec(name)
        for name in (None, 3):
            with self.subTest(name=name):
                with self.assertRaises(TypeError):
                    ColumnSpec(name)

    def test_rejects_unknown_type(self) -> None:
        for kind in ("date", "INT", ""):
            with self.subTest(kind=kind):
                with self.assertRaises(ValueError):
                    ColumnSpec("a", kind)
        for kind in (None, 1):
            with self.subTest(kind=kind):
                with self.assertRaises(TypeError):
                    ColumnSpec("a", kind)

    def test_rejects_non_bool_required(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec("a", "str", 1)
        with self.assertRaises(TypeError):
            ColumnSpec("a", "str", None)


class TestCsvSchema(unittest.TestCase):
    def test_list_columns_become_tuple(self) -> None:
        schema = CsvSchema([ColumnSpec("a")])
        self.assertIsInstance(schema.columns, tuple)

    def test_rejects_empty_columns(self) -> None:
        with self.assertRaises(ValueError):
            CsvSchema(())

    def test_rejects_non_sequence_columns(self) -> None:
        for columns in ("ab", None, {"a": 1}, ColumnSpec("a")):
            with self.subTest(columns=columns):
                with self.assertRaises(TypeError):
                    CsvSchema(columns)

    def test_rejects_non_spec_entries(self) -> None:
        for entry in ("a", ["a"], None):
            with self.subTest(entry=entry):
                with self.assertRaises(TypeError):
                    CsvSchema((ColumnSpec("a"), entry))

    def test_rejects_duplicate_names(self) -> None:
        with self.assertRaises(ValueError):
            CsvSchema((ColumnSpec("a"), ColumnSpec("a", "int")))

    def test_rejects_non_bool_allow_extra(self) -> None:
        with self.assertRaises(TypeError):
            CsvSchema((ColumnSpec("a"),), allow_extra_columns=0)


class TestCoerceValue(unittest.TestCase):
    def test_str_is_stripped(self) -> None:
        self.assertEqual(coerce_value("  hi  ", "str"), "hi")

    def test_int_happy_and_boundaries(self) -> None:
        cases = {"0": 0, "-7": -7, "+3": 3, " 42 ": 42, "00012": 12}
        for raw, value in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(coerce_value(raw, "int"), value)

    def test_int_huge_digits_is_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            coerce_value("9" * 5000, "int")

    def test_int_rejects_malformed(self) -> None:
        for raw in ("", "1.5", "1e3", "abc", "1_000", "--1", " "):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    coerce_value(raw, "int")

    def test_float_happy(self) -> None:
        cases = {"1.5": 1.5, "-0.25": -0.25, "3": 3.0, ".5": 0.5, "2e3": 2000.0, "5.": 5.0}
        for raw, value in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(coerce_value(raw, "float"), value)

    def test_float_rejects_non_finite_and_overflow(self) -> None:
        for raw in ("nan", "inf", "-Infinity", "1e400", "1" * 400 + ".0e999"):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    coerce_value(raw, "float")

    def test_float_rejects_malformed(self) -> None:
        for raw in ("", "1,5", "abc", "1.2.3", "e5", "."):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    coerce_value(raw, "float")

    def test_bool_words(self) -> None:
        for raw in ("true", "YES", "1", " False ", "no", "0"):
            with self.subTest(raw=raw):
                self.assertIsInstance(coerce_value(raw, "bool"), bool)
        self.assertIs(coerce_value("Yes", "bool"), True)
        self.assertIs(coerce_value("0", "bool"), False)

    def test_bool_rejects_other_words(self) -> None:
        for raw in ("2", "on", "y", "t", ""):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    coerce_value(raw, "bool")

    def test_rejects_non_string_raw(self) -> None:
        for raw in (1, None, ["1"], b"1"):
            with self.subTest(raw=raw):
                with self.assertRaises(TypeError):
                    coerce_value(raw, "int")

    def test_rejects_unknown_type(self) -> None:
        for kind in ("date", "INT", ""):
            with self.subTest(kind=kind):
                with self.assertRaises(ValueError):
                    coerce_value("1", kind)
        for kind in (None, ["int"]):
            with self.subTest(kind=kind):
                with self.assertRaises(TypeError):
                    coerce_value("1", kind)

    def test_column_types_constant(self) -> None:
        self.assertEqual(COLUMN_TYPES, frozenset({"str", "int", "float", "bool"}))


class TestValidateHeader(unittest.TestCase):
    def test_matching_header_has_no_errors(self) -> None:
        self.assertEqual(validate_header(["id", "name", "score", "active"], SCHEMA), ())

    def test_whitespace_around_names_is_ignored(self) -> None:
        self.assertEqual(validate_header([" id ", "name", "score", "active"], SCHEMA), ())

    def test_missing_required_column_reported(self) -> None:
        self.assertEqual(
            validate_header(["id", "score", "active"], SCHEMA),
            ("missing required column 'name'",),
        )

    def test_optional_column_may_be_absent(self) -> None:
        self.assertEqual(validate_header(["id", "name", "score", "active"], SCHEMA), ())

    def test_unexpected_column_reported_sorted(self) -> None:
        errors = validate_header(["zeta", "id", "name", "score", "active", "alpha"], SCHEMA)
        self.assertEqual(errors, ("unexpected column 'alpha'", "unexpected column 'zeta'"))

    def test_extra_columns_allowed_when_configured(self) -> None:
        schema = CsvSchema(SCHEMA.columns, allow_extra_columns=True)
        self.assertEqual(validate_header(["id", "name", "score", "active", "x"], schema), ())

    def test_duplicate_blank_and_missing_all_reported(self) -> None:
        errors = validate_header(["id", "id", "", "score", "active"], SCHEMA)
        self.assertEqual(
            errors,
            (
                "duplicate column 'id'",
                "header contains a blank column name",
                "missing required column 'name'",
            ),
        )

    def test_empty_header(self) -> None:
        self.assertEqual(validate_header([], SCHEMA), ("header row is empty",))

    def test_rejects_wrong_argument_types(self) -> None:
        with self.assertRaises(TypeError):
            validate_header("id,name", SCHEMA)
        with self.assertRaises(TypeError):
            validate_header(["id", ["name"]], SCHEMA)
        with self.assertRaises(TypeError):
            validate_header(["id", None], SCHEMA)
        with self.assertRaises(TypeError):
            validate_header(["id"], {"id": 1})


class TestValidateCsvText(unittest.TestCase):
    def test_happy_path_coerces_rows_in_order(self) -> None:
        text = f"{HEADER}\n1,alice,2.5,yes,hello\n2,bob,-1,0,\n"
        report = validate_csv_text(text, SCHEMA)
        self.assertIsInstance(report, CsvValidationReport)
        self.assertTrue(report.ok)
        self.assertEqual(
            report.rows,
            (
                {"id": 1, "name": "alice", "score": 2.5, "active": True, "note": "hello"},
                {"id": 2, "name": "bob", "score": -1.0, "active": False, "note": None},
            ),
        )

    def test_columns_may_be_reordered_and_extra_ignored_when_allowed(self) -> None:
        schema = CsvSchema(SCHEMA.columns, allow_extra_columns=True)
        text = "name,extra,id,score,active\nann,zz,7,1,true\n"
        report = validate_csv_text(text, schema)
        self.assertTrue(report.ok)
        self.assertEqual(report.rows, ({"id": 7, "name": "ann", "score": 1.0, "active": True, "note": None},))

    def test_missing_optional_column_yields_none(self) -> None:
        report = validate_csv_text("id,name,score,active\n1,a,1,1\n", SCHEMA)
        self.assertEqual(report.rows[0]["note"], None)

    def test_empty_text_reports_missing_header(self) -> None:
        report = validate_csv_text("", SCHEMA)
        self.assertFalse(report.ok)
        self.assertEqual(report.header_errors, ("header row is missing",))
        self.assertEqual(report.rows, ())

    def test_bad_header_stops_row_validation(self) -> None:
        report = validate_csv_text("id,name\n1,a\n", SCHEMA)
        self.assertEqual(report.header_errors, ("missing required column 'active'", "missing required column 'score'"))
        self.assertEqual(report.row_errors, ())
        self.assertEqual(report.rows, ())

    def test_header_only_is_ok_with_no_rows(self) -> None:
        report = validate_csv_text(HEADER + "\n", SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.rows, ())

    def test_blank_lines_are_skipped(self) -> None:
        report = validate_csv_text(f"{HEADER}\n\n1,a,1,1,\n\n", SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(len(report.rows), 1)

    def test_wrong_field_count_reported_as_record_error(self) -> None:
        report = validate_csv_text(f"{HEADER}\n1,a,1,1\n1,a,1,1,x,y\n", SCHEMA)
        self.assertEqual(
            report.row_errors,
            (
                RowError(2, None, "expected 5 fields, got 4"),
                RowError(3, None, "expected 5 fields, got 6"),
            ),
        )
        self.assertEqual(report.rows, ())

    def test_bad_cells_reported_per_column_and_row_excluded(self) -> None:
        text = f"{HEADER}\nx,a,oops,maybe,\n2,b,1,1,\n"
        report = validate_csv_text(text, SCHEMA)
        self.assertEqual(
            report.row_errors,
            (
                RowError(2, "active", "'maybe' is not a boolean"),
                RowError(2, "id", "'x' is not an integer"),
                RowError(2, "score", "'oops' is not a number"),
            ),
        )
        self.assertEqual(report.rows, ({"id": 2, "name": "b", "score": 1.0, "active": True, "note": None},))

    def test_required_empty_cell_reported(self) -> None:
        report = validate_csv_text(f"{HEADER}\n1,  ,1,1,\n", SCHEMA)
        self.assertEqual(report.row_errors, (RowError(2, "name", "required value is empty"),))

    def test_row_errors_sorted_by_line_then_column(self) -> None:
        text = f"{HEADER}\nq,,z,1,\n\"unterminated\n"
        report = validate_csv_text(text, SCHEMA)
        keys = [(error.line, error.column or "") for error in report.row_errors]
        self.assertEqual(keys, sorted(keys))
        self.assertGreaterEqual(len(report.row_errors), 3)

    def test_malformed_quote_reported_not_raised(self) -> None:
        report = validate_csv_text(f'{HEADER}\n1,"a\nb"x,1,1,\n', SCHEMA)
        self.assertFalse(report.ok)
        self.assertTrue(any("malformed" in error.message for error in report.row_errors))

    def test_quoted_fields_with_commas_and_newlines(self) -> None:
        report = validate_csv_text(f'{HEADER}\n1,"a, b\nc",1,1,"x"\n', SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.rows[0]["name"], "a, b\nc")

    def test_crlf_line_endings(self) -> None:
        report = validate_csv_text(f"{HEADER}\r\n1,a,1,1,\r\n2,b,2,0,\r\n", SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual([row["id"] for row in report.rows], [1, 2])

    def test_deterministic_output(self) -> None:
        text = f"{HEADER}\nx,,oops,z,\n"
        self.assertEqual(validate_csv_text(text, SCHEMA), validate_csv_text(text, SCHEMA))

    def test_report_is_frozen(self) -> None:
        report = validate_csv_text(HEADER + "\n", SCHEMA)
        with self.assertRaises(AttributeError):
            report.rows = ()  # type: ignore[misc]

    def test_rejects_wrong_argument_types(self) -> None:
        with self.assertRaises(TypeError):
            validate_csv_text(None, SCHEMA)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_csv_text(b"id\n", SCHEMA)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_csv_text(HEADER, [ColumnSpec("id")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_csv_text(HEADER, None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
