import unittest
from dataclasses import FrozenInstanceError
from datetime import date

from repo_ready.d28c_csv_schema_023 import (
    ColumnSpec,
    CsvSchema,
    coerce_value,
    render_report,
    validate_csv_text,
    validate_rows,
)

SCHEMA = CsvSchema(
    (
        ColumnSpec("id", "int"),
        ColumnSpec("name"),
        ColumnSpec("score", "float", required=False),
        ColumnSpec("ok", "bool", required=False),
        ColumnSpec("day", "date", required=False),
    )
)


def codes(report):
    return [(e.row, e.column, e.code) for e in report.errors]


class TestCoerce(unittest.TestCase):
    def test_values(self) -> None:
        self.assertEqual(coerce_value(" -7 ", "int"), -7)
        self.assertEqual(coerce_value("1.5", "float"), 1.5)
        self.assertIs(coerce_value("TRUE", "bool"), True)
        self.assertIs(coerce_value("0", "bool"), False)
        self.assertEqual(coerce_value("2026-02-28", "date"), date(2026, 2, 28))
        self.assertEqual(coerce_value(" x ", "str"), " x ")

    def test_invalid(self) -> None:
        for text, t in [("1.0", "int"), ("", "int"), ("nan", "float"), ("inf", "float"),
                        ("maybe", "bool"), ("2026-02-30", "date"), ("2026-2-3", "date"),
                        ("\u0661\u0662", "int")]:
            with self.subTest(text=text, t=t), self.assertRaises(ValueError):
                coerce_value(text, t)

    def test_bad_type(self) -> None:
        with self.assertRaises(ValueError):
            coerce_value("x", "blob")
        with self.assertRaises(ValueError):
            coerce_value(3, "int")  # type: ignore[arg-type]


class TestSchema(unittest.TestCase):
    def test_invalid_specs(self) -> None:
        for fn in (
            lambda: ColumnSpec(""),
            lambda: ColumnSpec("a", "blob"),
            lambda: ColumnSpec("a", required="yes"),  # type: ignore[arg-type]
            lambda: CsvSchema(()),
            lambda: CsvSchema((ColumnSpec("a"), ColumnSpec("a"))),
            lambda: CsvSchema(("a",)),  # type: ignore[arg-type]
        ):
            with self.assertRaises(ValueError):
                fn()

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            SCHEMA.allow_extra_columns = True  # type: ignore[misc]


class TestValidate(unittest.TestCase):
    def test_happy_path(self) -> None:
        r = validate_rows([["id", "name", "score"], ["1", "a", "2.5"], ["2", "b", ""]], SCHEMA)
        self.assertTrue(r.ok)
        self.assertEqual(r.rows[0], {"id": 1, "name": "a", "score": 2.5})
        self.assertIsNone(r.rows[1]["score"])
        self.assertEqual(render_report(r), "OK: 2 rows\n")

    def test_header_only_and_blank_lines(self) -> None:
        r = validate_rows([["id", "name"], [], [""]], SCHEMA)
        self.assertTrue(r.ok)
        self.assertEqual(r.rows, ())

    def test_empty_input(self) -> None:
        self.assertEqual(codes(validate_rows([], SCHEMA)), [(1, "", "empty_input")])
        self.assertEqual(codes(validate_rows([[]], SCHEMA)), [(1, "", "empty_header")])

    def test_header_errors(self) -> None:
        r = validate_rows([["id", "zzz"]], SCHEMA)
        self.assertEqual(codes(r), [(1, "name", "missing_column"), (1, "zzz", "unexpected_column")])
        r = validate_rows([["id", "id", "name"]], SCHEMA)
        self.assertEqual(codes(r), [(1, "id", "duplicate_column")])
        r = validate_rows([["id", "", "name"]], SCHEMA)
        self.assertEqual(codes(r), [(1, "", "empty_column_name")])

    def test_extra_allowed(self) -> None:
        s = CsvSchema((ColumnSpec("a"),), allow_extra_columns=True)
        r = validate_rows([["a", "x"], ["1", "y"]], s)
        self.assertTrue(r.ok)
        self.assertEqual(r.rows[0], {"a": "1", "x": "y"})

    def test_row_errors_sorted(self) -> None:
        rows = [["name", "id", "score"], ["", "x", "bad"], ["a", "1"], ["b", "", "1"]]
        r = validate_rows(rows, SCHEMA)
        self.assertEqual(
            codes(r),
            [
                (2, "id", "invalid_value"),
                (2, "name", "required_value"),
                (2, "score", "invalid_value"),
                (3, "", "field_count"),
                (4, "id", "required_value"),
            ],
        )
        self.assertEqual(r, validate_rows(rows, SCHEMA))
        self.assertIn("row 3 [-] field_count: expected 3 fields, got 2", render_report(r))

    def test_invalid_inputs(self) -> None:
        for rows in ("a,b", [["id", "name"], "1,a"], [["id", "name"], [1, "a"]], [("id", 5)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                validate_rows(rows, SCHEMA)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            validate_rows([["a"]], None)  # type: ignore[arg-type]

    def test_generator_input(self) -> None:
        r = validate_rows((x for x in [["id", "name"], ["1", "a"]]), SCHEMA)
        self.assertTrue(r.ok)


class TestText(unittest.TestCase):
    def test_text(self) -> None:
        r = validate_csv_text('id,name,day\n1,"a,b",2026-01-02\n', SCHEMA)
        self.assertTrue(r.ok)
        self.assertEqual(r.rows[0]["name"], "a,b")
        self.assertEqual(r.rows[0]["day"], date(2026, 1, 2))

    def test_empty_text(self) -> None:
        self.assertEqual(codes(validate_csv_text("", SCHEMA)), [(1, "", "empty_input")])

    def test_malformed(self) -> None:
        with self.assertRaises(ValueError):
            validate_csv_text('id,name\n1,"a"b\n', SCHEMA)
        with self.assertRaises(ValueError):
            validate_csv_text(5, SCHEMA)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
