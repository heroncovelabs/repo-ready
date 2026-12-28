import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_csv_schema_143 import (
    ColumnSpec,
    CsvSchema,
    RowError,
    coerce_value,
    format_errors,
    validate_csv,
    validate_header,
)

SCHEMA = CsvSchema(
    (
        ColumnSpec("id", "int", minimum=1),
        ColumnSpec("name"),
        ColumnSpec("score", "float", nullable=True, minimum=0, maximum=100),
        ColumnSpec("active", "bool", required=False),
    )
)


def codes(errors: tuple[RowError, ...] | list[RowError]) -> list[tuple]:
    return [(e.row, e.column, e.code) for e in errors]


class TestCoerceValue(unittest.TestCase):
    def test_str_is_returned_verbatim(self) -> None:
        self.assertEqual(coerce_value("  a b ", "str"), "  a b ")

    def test_int(self) -> None:
        self.assertEqual(coerce_value(" 42 ", "int"), 42)
        self.assertEqual(coerce_value("-7", "int"), -7)
        self.assertEqual(coerce_value("+0", "int"), 0)
        for bad in ("4.2", "1e3", "abc", "1_000", "--1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                coerce_value(bad, "int")

    def test_float(self) -> None:
        self.assertEqual(coerce_value("2.5", "float"), 2.5)
        self.assertEqual(coerce_value("1e3", "float"), 1000.0)
        for bad in ("nan", "inf", "-Infinity", "x"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                coerce_value(bad, "float")

    def test_bool(self) -> None:
        for raw in ("true", "YES", " 1 "):
            self.assertIs(coerce_value(raw, "bool"), True)
        for raw in ("False", "no", "0"):
            self.assertIs(coerce_value(raw, "bool"), False)
        with self.assertRaises(ValueError):
            coerce_value("maybe", "bool")

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            coerce_value(5, "int")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            coerce_value("1", "date")


class TestSchemaValidation(unittest.TestCase):
    def test_column_spec_rejects_bad_definitions(self) -> None:
        with self.assertRaises(ValueError):
            ColumnSpec("")
        with self.assertRaises(ValueError):
            ColumnSpec(" id ")
        with self.assertRaises(ValueError):
            ColumnSpec("id", "date")
        with self.assertRaises(ValueError):
            ColumnSpec("name", "str", minimum=0)
        with self.assertRaises(TypeError):
            ColumnSpec("n", "int", minimum=True)
        with self.assertRaises(ValueError):
            ColumnSpec("n", "float", maximum=float("inf"))
        with self.assertRaises(ValueError):
            ColumnSpec("n", "int", minimum=5, maximum=1)

    def test_schema_rejects_bad_columns(self) -> None:
        with self.assertRaises(ValueError):
            CsvSchema(())
        with self.assertRaises(TypeError):
            CsvSchema([ColumnSpec("a")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CsvSchema(("a",))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CsvSchema((ColumnSpec("a"), ColumnSpec("a")))

    def test_dataclasses_are_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            SCHEMA.allow_extra_columns = True  # type: ignore[misc]


class TestValidateHeader(unittest.TestCase):
    def test_valid_header_in_any_order(self) -> None:
        self.assertEqual(validate_header(["name", " id ", "score"], SCHEMA), [])

    def test_reports_errors_in_deterministic_order(self) -> None:
        errors = validate_header(["zeta", "", "id", "id", "alpha"], SCHEMA)
        self.assertEqual(
            codes(errors),
            [
                (0, None, "blank_column"),
                (0, "id", "duplicate_column"),
                (0, "name", "missing_column"),
                (0, "score", "missing_column"),
                (0, "zeta", "unexpected_column"),
                (0, "alpha", "unexpected_column"),
            ],
        )

    def test_extra_columns_allowed(self) -> None:
        schema = CsvSchema((ColumnSpec("id"),), allow_extra_columns=True)
        self.assertEqual(validate_header(["id", "extra"], schema), [])

    def test_rejects_non_string_header(self) -> None:
        with self.assertRaises(TypeError):
            validate_header("id,name", SCHEMA)
        with self.assertRaises(TypeError):
            validate_header(["id", 3], SCHEMA)  # type: ignore[list-item]


class TestValidateCsv(unittest.TestCase):
    def test_happy_path(self) -> None:
        text = "id,name,score,active\n1,Ada,99.5,yes\n2,Bob,,no\n"
        report = validate_csv(text, SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.header, ("id", "name", "score", "active"))
        self.assertEqual(
            report.records,
            (
                {"id": 1, "name": "Ada", "score": 99.5, "active": True},
                {"id": 2, "name": "Bob", "score": None, "active": False},
            ),
        )

    def test_optional_column_absent_yields_none(self) -> None:
        report = validate_csv("name,id,score\r\nAda,3,0\r\n", SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(
            report.records, ({"id": 3, "name": "Ada", "score": 0.0, "active": None},)
        )

    def test_quoted_multiline_field_is_one_record(self) -> None:
        text = 'id,name,score\n1,"Ada\nLovelace",5\n2,Bob,6\n'
        report = validate_csv(text, SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual([r["name"] for r in report.records], ["Ada\nLovelace", "Bob"])

    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            with self.subTest(text=text):
                report = validate_csv(text, SCHEMA)
                self.assertEqual(report.header, ())
                self.assertEqual(report.records, ())
                self.assertEqual(codes(report.errors), [(0, None, "empty_input")])

    def test_header_only_is_valid(self) -> None:
        report = validate_csv("id,name,score", SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.records, ())

    def test_header_errors_skip_row_validation(self) -> None:
        report = validate_csv("id,score\nx,y\n", SCHEMA)
        self.assertEqual(codes(report.errors), [(0, "name", "missing_column")])
        self.assertEqual(report.records, ())

    def test_boundary_values(self) -> None:
        text = "id,name,score\n1,a,0\n2,b,100\n0,c,100.01\n4,d,-0.5\n"
        report = validate_csv(text, SCHEMA)
        self.assertEqual([r["id"] for r in report.records], [1, 2])
        self.assertEqual(
            codes(report.errors),
            [
                (3, "id", "out_of_range"),
                (3, "score", "out_of_range"),
                (4, "score", "out_of_range"),
            ],
        )

    def test_row_errors_are_ordered_by_row_then_schema_column(self) -> None:
        text = (
            "active,score,name,id\n"
            "maybe,abc,,x\n"
            "true,1,ok,5\n"
            "1,2\n"
            "\n"
            "no,3,Cy,6,extra\n"
        )
        report = validate_csv(text, SCHEMA)
        self.assertEqual(
            codes(report.errors),
            [
                (1, "id", "invalid_type"),
                (1, "name", "missing_value"),
                (1, "score", "invalid_type"),
                (1, "active", "invalid_type"),
                (3, None, "field_count"),
                (4, None, "field_count"),
            ],
        )
        self.assertEqual(
            report.records, ({"id": 5, "name": "ok", "score": 1.0, "active": True},)
        )

    def test_output_is_deterministic(self) -> None:
        text = "id,name,score\nx,,y\n1\n"
        first = validate_csv(text, SCHEMA)
        self.assertEqual(first, validate_csv(text, SCHEMA))
        self.assertEqual(format_errors(first), format_errors(validate_csv(text, SCHEMA)))

    def test_malformed_csv_is_reported(self) -> None:
        text = 'id,name,score\n1,a,2\n2,"b"x,3\n'
        report = validate_csv(text, SCHEMA)
        self.assertEqual(codes(report.errors), [(2, None, "malformed_csv")])
        self.assertEqual(len(report.records), 1)

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            validate_csv(b"id\n", SCHEMA)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_csv("id\n", {"id": "int"})  # type: ignore[arg-type]


class TestFormatErrors(unittest.TestCase):
    def test_lines(self) -> None:
        report = validate_csv("id,name,score\nx,a,1\n1,2\n", SCHEMA)
        self.assertEqual(
            format_errors(report),
            [
                "row 1, column 'id': invalid_type: 'x' is not an integer",
                "row 2: field_count: expected 3 fields, got 2",
            ],
        )

    def test_ok_report_has_no_lines(self) -> None:
        self.assertEqual(format_errors(validate_csv("id,name,score\n", SCHEMA)), [])


if __name__ == "__main__":
    unittest.main()
