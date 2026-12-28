import unittest

from repo_ready.d28c_csv_schema_003 import (
    ColumnSpec,
    CsvSchema,
    RowError,
    ValidationReport,
    coerce_value,
    validate_csv,
    validate_header,
    validate_rows,
)


def schema(**kwargs: bool) -> CsvSchema:
    return CsvSchema(
        (
            ColumnSpec("id", "int", minimum=1),
            ColumnSpec("name"),
            ColumnSpec("score", "float", required=False, minimum=0, maximum=100),
            ColumnSpec("active", "bool", required=False),
        ),
        **kwargs,
    )


class TestColumnSpec(unittest.TestCase):
    def test_defaults(self) -> None:
        spec = ColumnSpec("name")
        self.assertEqual((spec.type, spec.required, spec.minimum, spec.maximum), ("str", True, None, None))

    def test_rejects_invalid_definitions(self) -> None:
        cases = [
            (TypeError, {"name": 3}),
            (ValueError, {"name": "  "}),
            (ValueError, {"name": "a", "type": "date"}),
            (TypeError, {"name": "a", "required": "yes"}),
            (TypeError, {"name": "a", "type": "int", "minimum": "1"}),
            (TypeError, {"name": "a", "type": "int", "minimum": True}),
            (ValueError, {"name": "a", "type": "float", "maximum": float("inf")}),
            (ValueError, {"name": "a", "type": "str", "minimum": 0}),
            (ValueError, {"name": "a", "type": "int", "minimum": 5, "maximum": 4}),
        ]
        for error, kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(error):
                ColumnSpec(**kwargs)

    def test_equal_bounds_allowed(self) -> None:
        self.assertEqual(ColumnSpec("a", "int", minimum=3, maximum=3).maximum, 3)


class TestCsvSchema(unittest.TestCase):
    def test_names_preserve_order(self) -> None:
        self.assertEqual(schema().names, ("id", "name", "score", "active"))

    def test_rejects_invalid_definitions(self) -> None:
        with self.assertRaises(TypeError):
            CsvSchema([ColumnSpec("a")])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CsvSchema(())
        with self.assertRaises(TypeError):
            CsvSchema(("a",))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CsvSchema((ColumnSpec("a"), ColumnSpec("a", "int")))
        with self.assertRaises(TypeError):
            CsvSchema((ColumnSpec("a"),), allow_extra_columns=1)  # type: ignore[arg-type]


class TestCoerceValue(unittest.TestCase):
    def test_valid_values(self) -> None:
        cases = [
            (" text ", ColumnSpec("a"), "text"),
            ("42", ColumnSpec("a", "int"), 42),
            ("-7", ColumnSpec("a", "int"), -7),
            ("+3", ColumnSpec("a", "int"), 3),
            ("2.5", ColumnSpec("a", "float"), 2.5),
            ("1e3", ColumnSpec("a", "float"), 1000.0),
            ("TRUE", ColumnSpec("a", "bool"), True),
            ("no", ColumnSpec("a", "bool"), False),
            ("0", ColumnSpec("a", "bool"), False),
            ("", ColumnSpec("a", "int"), None),
            ("   ", ColumnSpec("a", "bool"), None),
        ]
        for raw, spec, expected in cases:
            with self.subTest(raw=raw, type=spec.type):
                value = coerce_value(raw, spec)
                self.assertEqual(value, expected)
                self.assertIs(type(value), type(expected))

    def test_invalid_values(self) -> None:
        cases = [
            ("4.0", ColumnSpec("a", "int")),
            ("1_000", ColumnSpec("a", "int")),
            ("abc", ColumnSpec("a", "float")),
            ("nan", ColumnSpec("a", "float")),
            ("-inf", ColumnSpec("a", "float")),
            ("maybe", ColumnSpec("a", "bool")),
        ]
        for raw, spec in cases:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                coerce_value(raw, spec)

    def test_bounds_are_inclusive(self) -> None:
        spec = ColumnSpec("a", "int", minimum=0, maximum=10)
        self.assertEqual(coerce_value("0", spec), 0)
        self.assertEqual(coerce_value("10", spec), 10)
        with self.assertRaisesRegex(ValueError, "below minimum"):
            coerce_value("-1", spec)
        with self.assertRaisesRegex(ValueError, "above maximum"):
            coerce_value("11", spec)

    def test_rejects_wrong_argument_types(self) -> None:
        with self.assertRaises(TypeError):
            coerce_value(5, ColumnSpec("a"))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            coerce_value("5", "int")  # type: ignore[arg-type]


class TestValidateHeader(unittest.TestCase):
    def test_valid_header_in_any_order(self) -> None:
        self.assertEqual(validate_header(["name", " id "], schema()), ())

    def test_reports_problems_in_deterministic_order(self) -> None:
        errors = validate_header(["zeta", "name", "", "name", "alpha"], schema())
        self.assertEqual(
            [(e.row, e.column, e.code) for e in errors],
            [
                (1, "id", "missing_column"),
                (1, "name", "duplicate_column"),
                (1, "", "blank_column"),
                (1, "alpha", "unexpected_column"),
                (1, "zeta", "unexpected_column"),
            ],
        )

    def test_extra_columns_can_be_allowed(self) -> None:
        self.assertEqual(validate_header(["id", "name", "extra"], schema(allow_extra_columns=True)), ())

    def test_rejects_wrong_argument_types(self) -> None:
        with self.assertRaises(TypeError):
            validate_header("id,name", schema())
        with self.assertRaises(TypeError):
            validate_header(["id", 2], schema())  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            validate_header(["id"], None)  # type: ignore[arg-type]


class TestValidateRows(unittest.TestCase):
    def test_happy_path_coerces_rows(self) -> None:
        report = validate_rows(
            [["id", "name", "score", "active"], ["1", "Ann", "99.5", "yes"], ["2", "Bob", "", ""]],
            schema(),
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.header, ("id", "name", "score", "active"))
        self.assertEqual(
            report.rows,
            (
                {"id": 1, "name": "Ann", "score": 99.5, "active": True},
                {"id": 2, "name": "Bob", "score": None, "active": None},
            ),
        )

    def test_optional_columns_may_be_absent(self) -> None:
        report = validate_rows([["name", "id"], ["Ann", "1"]], schema())
        self.assertEqual(report.rows, ({"id": 1, "name": "Ann", "score": None, "active": None},))

    def test_empty_input(self) -> None:
        report = validate_rows([], schema())
        self.assertFalse(report.ok)
        self.assertEqual(report.header, ())
        self.assertEqual([e.code for e in report.errors], ["empty_input"])

    def test_header_only_is_valid(self) -> None:
        report = validate_rows([["id", "name"]], schema())
        self.assertEqual(report, ValidationReport(("id", "name"), (), ()))

    def test_header_errors_skip_data_rows(self) -> None:
        report = validate_rows([["name"], ["Ann"], ["x", "y"]], schema())
        self.assertEqual([(e.row, e.code) for e in report.errors], [(1, "missing_column")])
        self.assertEqual(report.rows, ())

    def test_unexpected_columns_still_check_rows(self) -> None:
        report = validate_rows([["id", "name", "extra"], ["0", "Ann", "x"]], schema())
        self.assertEqual(
            [(e.row, e.column, e.code) for e in report.errors],
            [(1, "extra", "unexpected_column"), (2, "id", "invalid_value")],
        )

    def test_row_errors_are_sorted_and_invalid_rows_dropped(self) -> None:
        report = validate_rows(
            [
                ["active", "score", "name", "id"],
                ["maybe", "101", "", "x"],
                ["yes", "5", "Ann", "3"],
                ["no", "1"],
                ["", "", "", ""],
                ["1", "-0.5", "Cy", "4"],
            ],
            schema(),
        )
        self.assertEqual(
            [(e.row, e.column, e.code) for e in report.errors],
            [
                (2, "id", "invalid_value"),
                (2, "name", "missing_value"),
                (2, "score", "invalid_value"),
                (2, "active", "invalid_value"),
                (4, "", "field_count"),
                (6, "score", "invalid_value"),
            ],
        )
        self.assertEqual(report.rows, ({"id": 3, "name": "Ann", "score": 5.0, "active": True},))
        self.assertEqual(report.errors[4].message, "expected 4 fields, found 2")

    def test_output_is_deterministic(self) -> None:
        records = [["id", "name"], ["a", ""], ["1"], ["2", "B"]]
        self.assertEqual(validate_rows(records, schema()), validate_rows(list(records), schema()))

    def test_rejects_wrong_argument_types(self) -> None:
        with self.assertRaises(TypeError):
            validate_rows("id,name", schema())
        with self.assertRaises(TypeError):
            validate_rows([["id", "name"], "1,Ann"], schema())
        with self.assertRaises(TypeError):
            validate_rows([["id", "name"], ["1", None]], schema())  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            validate_rows([["id"]], {"id": "int"})  # type: ignore[arg-type]


class TestValidateCsv(unittest.TestCase):
    def test_parses_quoted_fields(self) -> None:
        report = validate_csv('id,name\r\n1,"Smith, Ann"\n\n2,"Bo ""B"""\n', schema())
        self.assertTrue(report.ok)
        self.assertEqual([row["name"] for row in report.rows], ["Smith, Ann", 'Bo "B"'])

    def test_custom_delimiter(self) -> None:
        report = validate_csv("id;name\n7;Ann\n", schema(), delimiter=";")
        self.assertEqual(report.rows, ({"id": 7, "name": "Ann", "score": None, "active": None},))

    def test_empty_text(self) -> None:
        self.assertEqual([e.code for e in validate_csv("", schema()).errors], ["empty_input"])

    def test_malformed_csv_keeps_earlier_results(self) -> None:
        report = validate_csv('id,name\n1,Ann\nx,B\n2,"bad"quote\n', schema())
        self.assertEqual(
            [(e.row, e.column, e.code) for e in report.errors],
            [(3, "id", "invalid_value"), (4, "", "malformed_csv")],
        )
        self.assertEqual(report.rows, ({"id": 1, "name": "Ann", "score": None, "active": None},))

    def test_malformed_header(self) -> None:
        report = validate_csv('"id\n', schema())
        self.assertEqual(report.header, ())
        self.assertEqual([e.code for e in report.errors], ["malformed_csv"])

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            validate_csv(b"id,name\n", schema())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_csv("id,name\n", schema(), delimiter=None)  # type: ignore[arg-type]
        for delimiter in ("", ";;", '"', "\n"):
            with self.subTest(delimiter=delimiter), self.assertRaises(ValueError):
                validate_csv("id,name\n", schema(), delimiter=delimiter)


class TestRowError(unittest.TestCase):
    def test_is_orderable_and_frozen(self) -> None:
        first = RowError(1, "a", "x", "m")
        second = RowError(2, "a", "x", "m")
        self.assertLess(first, second)
        with self.assertRaises(AttributeError):
            first.row = 3  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
