import unittest

from repo_ready.d28c_csv_schema_173 import (
    ColumnSpec,
    CsvSchema,
    RowError,
    ValidationReport,
    coerce_value,
    format_report,
    validate_csv,
    validate_header,
)


def _schema(allow_extra_columns: bool = False) -> CsvSchema:
    return CsvSchema(
        columns=(
            ColumnSpec("id", "int"),
            ColumnSpec("name"),
            ColumnSpec("score", "float", required=False, nullable=True),
            ColumnSpec("active", "bool", required=False),
        ),
        allow_extra_columns=allow_extra_columns,
    )


def _codes(report: ValidationReport) -> list[tuple[int, str | None, str]]:
    return [(error.row, error.column, error.code) for error in report.errors]


class TestColumnSpec(unittest.TestCase):
    def test_defaults(self) -> None:
        spec = ColumnSpec("name")
        self.assertEqual(spec.kind, "str")
        self.assertTrue(spec.required)
        self.assertFalse(spec.nullable)

    def test_rejects_blank_name(self) -> None:
        for name in ("", "   "):
            with self.subTest(name=name), self.assertRaises(ValueError):
                ColumnSpec(name)

    def test_rejects_non_string_name(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec(1)  # type: ignore[arg-type]

    def test_rejects_unknown_kind(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported column type"):
            ColumnSpec("when", "date")

    def test_rejects_non_bool_flags(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec("a", required=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ColumnSpec("a", nullable="yes")  # type: ignore[arg-type]


class TestCsvSchema(unittest.TestCase):
    def test_rejects_empty_columns(self) -> None:
        with self.assertRaises(ValueError):
            CsvSchema(columns=())

    def test_rejects_list_columns(self) -> None:
        with self.assertRaises(TypeError):
            CsvSchema(columns=[ColumnSpec("a")])  # type: ignore[arg-type]

    def test_rejects_non_spec_entries(self) -> None:
        with self.assertRaises(TypeError):
            CsvSchema(columns=("a",))  # type: ignore[arg-type]

    def test_rejects_duplicate_names(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            CsvSchema(columns=(ColumnSpec("a"), ColumnSpec("a", "int")))

    def test_rejects_non_bool_allow_extra(self) -> None:
        with self.assertRaises(TypeError):
            CsvSchema(columns=(ColumnSpec("a"),), allow_extra_columns=None)  # type: ignore[arg-type]

    def test_position(self) -> None:
        schema = _schema()
        self.assertEqual(schema.position("id"), 0)
        self.assertEqual(schema.position("active"), 3)
        self.assertEqual(schema.position("unknown"), 4)


class TestCoerceValue(unittest.TestCase):
    def test_str_is_returned_verbatim(self) -> None:
        self.assertEqual(coerce_value(" a b ", "str"), " a b ")

    def test_int(self) -> None:
        cases = {"0": 0, "42": 42, "-7": -7, "+3": 3, " 5 ": 5, "007": 7}
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(coerce_value(raw, "int"), expected)

    def test_int_large_boundary(self) -> None:
        big = "9" * 40
        self.assertEqual(coerce_value(big, "int"), int(big))

    def test_int_rejects(self) -> None:
        for raw in ("1.0", "1e3", "abc", "1_000", "--1", "0x10", "١٢"):
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "integer"):
                coerce_value(raw, "int")

    def test_float(self) -> None:
        cases = {"1": 1.0, "-2.5": -2.5, ".5": 0.5, "3.": 3.0, "1e-3": 0.001, "+4E2": 400.0}
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(coerce_value(raw, "float"), expected)

    def test_float_rejects_non_finite_and_garbage(self) -> None:
        for raw in ("nan", "inf", "-Infinity", "1e999", "1,5", "e5", ".", "abc"):
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "finite number"):
                coerce_value(raw, "float")

    def test_bool(self) -> None:
        for raw in ("true", "TRUE", "Yes", "1"):
            with self.subTest(raw=raw):
                self.assertIs(coerce_value(raw, "bool"), True)
        for raw in ("false", "False", "no", "0"):
            with self.subTest(raw=raw):
                self.assertIs(coerce_value(raw, "bool"), False)

    def test_bool_rejects(self) -> None:
        for raw in ("y", "on", "2", "truthy"):
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "boolean"):
                coerce_value(raw, "bool")

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            coerce_value(1, "int")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            coerce_value("1", "decimal")


class TestValidateHeader(unittest.TestCase):
    def test_valid_header_any_order(self) -> None:
        self.assertEqual(validate_header(["score", "name", "id"], _schema()), ())

    def test_missing_required_columns_in_schema_order(self) -> None:
        errors = validate_header(["score"], _schema())
        self.assertEqual(
            [(e.column, e.code) for e in errors],
            [("id", "missing_column"), ("name", "missing_column")],
        )
        self.assertTrue(all(e.row == 1 for e in errors))

    def test_unexpected_duplicate_and_blank(self) -> None:
        errors = validate_header(["id", "name", "zeta", "", "alpha", "id"], _schema())
        self.assertEqual(
            [(e.column, e.code) for e in errors],
            [
                (None, "blank_column"),
                ("id", "duplicate_column"),
                ("alpha", "unexpected_column"),
                ("zeta", "unexpected_column"),
            ],
        )

    def test_extra_columns_allowed(self) -> None:
        errors = validate_header(["id", "name", "extra"], _schema(allow_extra_columns=True))
        self.assertEqual(errors, ())

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            validate_header("id,name", _schema())
        with self.assertRaises(TypeError):
            validate_header(["id", 2], _schema())  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            validate_header(["id"], object())  # type: ignore[arg-type]


class TestValidateCsv(unittest.TestCase):
    def test_happy_path(self) -> None:
        text = "id,name,score,active\n1,Ada,9.5,yes\n2,Bob,,no\n"
        report = validate_csv(text, _schema())
        self.assertTrue(report.ok)
        self.assertEqual(report.header, ("id", "name", "score", "active"))
        self.assertEqual(report.rows_checked, 2)
        self.assertEqual(
            report.rows,
            (
                {"id": 1, "name": "Ada", "score": 9.5, "active": True},
                {"id": 2, "name": "Bob", "score": None, "active": False},
            ),
        )

    def test_rows_keyed_in_schema_order_and_optional_absent(self) -> None:
        report = validate_csv("name,id\nAda,1\n", _schema())
        self.assertTrue(report.ok)
        self.assertEqual(list(report.rows[0]), ["id", "name", "score", "active"])
        self.assertEqual(report.rows[0], {"id": 1, "name": "Ada", "score": None, "active": None})

    def test_header_only(self) -> None:
        report = validate_csv("id,name\n", _schema())
        self.assertTrue(report.ok)
        self.assertEqual(report.rows, ())
        self.assertEqual(report.rows_checked, 0)

    def test_empty_input(self) -> None:
        for text in ("", "\n", "\r\n"):
            with self.subTest(text=text):
                report = validate_csv(text, _schema())
                self.assertFalse(report.ok)
                self.assertEqual(_codes(report), [(1, None, "empty_input")])
                self.assertEqual(report.header, ())

    def test_header_errors_stop_row_validation(self) -> None:
        report = validate_csv("id,extra\nx,y\n", _schema())
        self.assertEqual(
            _codes(report),
            [(1, "name", "missing_column"), (1, "extra", "unexpected_column")],
        )
        self.assertEqual(report.rows_checked, 0)

    def test_row_errors_sorted_by_row_then_column(self) -> None:
        text = (
            "active,score,name,id\n"
            "maybe,abc,,x\n"
            "true,1.5,Ann,3\n"
            "1,inf,Cy,4.0\n"
        )
        report = validate_csv(text, _schema())
        self.assertEqual(
            _codes(report),
            [
                (2, "id", "invalid_int"),
                (2, "name", "empty_value"),
                (2, "score", "invalid_float"),
                (2, "active", "invalid_bool"),
                (4, "id", "invalid_int"),
                (4, "score", "invalid_float"),
            ],
        )
        self.assertEqual(report.rows, ({"id": 3, "name": "Ann", "score": 1.5, "active": True},))
        self.assertEqual(report.rows_checked, 3)

    def test_whitespace_only_cell_is_empty(self) -> None:
        report = validate_csv("id,name\n1,   \n", _schema())
        self.assertEqual(_codes(report), [(2, "name", "empty_value")])

    def test_field_count_mismatch(self) -> None:
        report = validate_csv("id,name\n1\n2,Bo,extra\n3,Cy\n", _schema())
        self.assertEqual(_codes(report), [(2, None, "field_count"), (3, None, "field_count")])
        self.assertEqual(report.errors[0].message, "expected 2 fields, got 1")
        self.assertEqual(report.rows, ({"id": 3, "name": "Cy", "score": None, "active": None},))

    def test_blank_lines_skipped_but_numbered(self) -> None:
        report = validate_csv("id,name\n\n1,Ada\n\nx,Bo\n", _schema())
        self.assertEqual(_codes(report), [(5, "id", "invalid_int")])
        self.assertEqual(report.rows_checked, 2)

    def test_quoted_fields(self) -> None:
        report = validate_csv('id,name\n1,"Lovelace, Ada"\n2,"say ""hi"""\n', _schema())
        self.assertTrue(report.ok)
        self.assertEqual([row["name"] for row in report.rows], ["Lovelace, Ada", 'say "hi"'])

    def test_malformed_record_stops_parsing(self) -> None:
        report = validate_csv('id,name\n1,Ada\n2,"Bo"x\n3,Cy\n', _schema())
        self.assertEqual(_codes(report), [(3, None, "malformed_record")])
        self.assertEqual(report.rows_checked, 1)

    def test_malformed_header(self) -> None:
        report = validate_csv('"id"x,name\n', _schema())
        self.assertEqual(_codes(report), [(1, None, "malformed_record")])

    def test_custom_delimiter(self) -> None:
        report = validate_csv("id;name\n1;Ada\n", _schema(), delimiter=";")
        self.assertTrue(report.ok)
        self.assertEqual(report.rows[0]["name"], "Ada")

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            validate_csv(b"id\n", _schema())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_csv("id\n", None)  # type: ignore[arg-type]
        for delimiter in ("", ";;", '"', "\n"):
            with self.subTest(delimiter=delimiter), self.assertRaises(ValueError):
                validate_csv("id\n", _schema(), delimiter=delimiter)

    def test_deterministic(self) -> None:
        text = "name,id\n,a\nB,\n"
        first = validate_csv(text, _schema())
        second = validate_csv(text, _schema())
        self.assertEqual(first, second)
        self.assertEqual(format_report(first), format_report(second))


class TestFormatReport(unittest.TestCase):
    def test_ok_report(self) -> None:
        report = validate_csv("id,name\n1,Ada\n", _schema())
        self.assertEqual(
            format_report(report),
            "status: ok\nrows checked: 1\nvalid rows: 1\nerrors: 0\n",
        )

    def test_invalid_report(self) -> None:
        report = validate_csv("id,name\nx,Ada\n1\n", _schema())
        self.assertEqual(
            format_report(report),
            "status: invalid\n"
            "rows checked: 2\n"
            "valid rows: 0\n"
            "errors: 2\n"
            "row 2, column 'id': invalid_int: expected an integer, got 'x'\n"
            "row 3: field_count: expected 2 fields, got 1\n",
        )

    def test_rejects_non_report(self) -> None:
        with self.assertRaises(TypeError):
            format_report("status: ok")  # type: ignore[arg-type]


class TestRowError(unittest.TestCase):
    def test_describe(self) -> None:
        self.assertEqual(RowError(1, None, "empty_input", "x").describe(), "row 1: empty_input: x")
        self.assertEqual(
            RowError(2, "id", "invalid_int", "bad").describe(),
            "row 2, column 'id': invalid_int: bad",
        )


if __name__ == "__main__":
    unittest.main()
