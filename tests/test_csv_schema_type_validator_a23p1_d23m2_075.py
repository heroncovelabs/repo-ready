import csv
import dataclasses
import io
import unittest
from datetime import date
from decimal import Decimal

from repo_ready.csv_schema_type_validator_a23p1_d23m2_075 import (
    COLUMN_TYPES,
    ColumnSpec,
    validate_csv,
)

SCHEMA = (
    ColumnSpec("id", "int"),
    ColumnSpec("price", "decimal"),
    ColumnSpec("active", "bool"),
    ColumnSpec("since", "date"),
)
HEADER = "id,price,active,since\r\n"
TEXT_PAIR = (ColumnSpec("a", "int", nullable=True), ColumnSpec("b", "int", nullable=True))


def locations(report):
    return [(e.row, e.column, e.code) for e in report.errors]


def check_one(kind, raw):
    quoted = '"' + raw.replace('"', '""') + '"'
    return validate_csv(quoted, [ColumnSpec("v", kind)], has_header=False)


class TestSchema(unittest.TestCase):
    def test_column_types(self) -> None:
        self.assertEqual(COLUMN_TYPES, ("int", "decimal", "bool", "date"))

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ColumnSpec("x", "float")

    def test_empty_schema_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_csv("", [])

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_csv("", [ColumnSpec("x", "int"), ColumnSpec("x", "bool")])


class TestTypes(unittest.TestCase):
    def test_valid_document_is_converted(self) -> None:
        text = HEADER + "1,9.50,true,2024-02-29\r\n-2,+.5,0,1999-12-31\r\n"
        report = validate_csv(text, SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.row_count, 2)
        self.assertEqual(
            report.rows,
            (
                (1, Decimal("9.50"), True, date(2024, 2, 29)),
                (-2, Decimal("0.5"), False, date(1999, 12, 31)),
            ),
        )
        self.assertEqual(str(report.rows[0][1]), "9.50")

    def test_accepted_values(self) -> None:
        cases = {
            "int": [("+7", 7), ("007", 7), ("9" * 40, int("9" * 40))],
            "decimal": [("3.", Decimal("3")), ("-1.5E+3", Decimal("-1500"))],
            "bool": [("TRUE", True), ("False", False), ("1", True), ("0", False)],
            "date": [("0001-01-01", date(1, 1, 1))],
        }
        for kind, pairs in cases.items():
            for raw, expected in pairs:
                with self.subTest(kind=kind, raw=raw):
                    self.assertEqual(check_one(kind, raw).rows, ((expected,),))

    def test_rejected_values(self) -> None:
        cases = {
            "int": [" 1", "1 ", "1.0", "1_000", "0x1", "+", "1\n", "\u0661", "9" * 5000],
            "decimal": ["NaN", "Infinity", "1,5", "1_0.5", ".", "1e", " 2", "\u0661.5",
                        "1e" + "9" * 30],
            "bool": ["yes", "t", "2", " true"],
            "date": ["2023-02-29", "2024-13-01", "20240101", "2024-1-1", "2024-W01-1",
                     "2024-01-01T00:00", "0000-01-01"],
        }
        for kind, values in cases.items():
            for raw in values:
                with self.subTest(kind=kind, raw=raw[:30]):
                    report = check_one(kind, raw)
                    self.assertEqual(locations(report), [(1, 1, "invalid_type")])
                    self.assertEqual(report.errors[0].value, raw)
                    self.assertEqual(report.rows, ())

    def test_empty_values_and_nullable(self) -> None:
        for kind in COLUMN_TYPES:
            with self.subTest(kind=kind):
                required = check_one(kind, "")
                self.assertEqual(locations(required), [(1, 1, "missing_value")])
                optional = validate_csv(
                    '""', [ColumnSpec("v", kind, nullable=True)], has_header=False
                )
                self.assertEqual(optional.rows, ((None,),))

    def test_collects_every_error_with_exact_positions(self) -> None:
        text = HEADER + "x,y,z,w\r\n1,2,true,2024-01-01\r\n3,,maybe,2024-01-01\r\n"
        report = validate_csv(text, SCHEMA)
        self.assertEqual(
            locations(report),
            [
                (2, 1, "invalid_type"),
                (2, 2, "invalid_type"),
                (2, 3, "invalid_type"),
                (2, 4, "invalid_type"),
                (4, 2, "missing_value"),
                (4, 3, "invalid_type"),
            ],
        )
        self.assertEqual([e.column_name for e in report.errors[:4]],
                         ["id", "price", "active", "since"])
        self.assertEqual(report.row_count, 3)
        self.assertEqual(len(report.rows), 1)


class TestHeaderAndShape(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(locations(validate_csv("", SCHEMA)), [(1, 1, "missing_header")])
        report = validate_csv("", SCHEMA, has_header=False)
        self.assertTrue(report.ok)
        self.assertEqual(report.row_count, 0)

    def test_header_only_and_bom(self) -> None:
        report = validate_csv("\N{ZERO WIDTH NO-BREAK SPACE}" + HEADER, SCHEMA)
        self.assertTrue(report.ok)
        self.assertEqual(report.row_count, 0)

    def test_header_mismatch_stops_validation(self) -> None:
        report = validate_csv("id,cost,active,Since\nbad,bad,bad,bad\n", SCHEMA)
        self.assertEqual(
            locations(report), [(1, 2, "header_mismatch"), (1, 4, "header_mismatch")]
        )
        self.assertEqual(report.errors[0].value, "cost")
        self.assertEqual(report.row_count, 0)

    def test_header_field_count_and_syntax(self) -> None:
        self.assertEqual(locations(validate_csv("id,price", SCHEMA)), [(1, 3, "field_count")])
        report = validate_csv('i"d,price,active,since\n', SCHEMA)
        self.assertEqual(locations(report), [(1, 1, "stray_quote")])

    def test_short_long_and_blank_records(self) -> None:
        text = HEADER + "1,2\r\n1,2,true,2024-01-01,extra\r\n\r\n"
        report = validate_csv(text, SCHEMA)
        self.assertEqual(
            locations(report),
            [(2, 3, "field_count"), (3, 5, "field_count"), (4, 2, "field_count")],
        )
        self.assertEqual(report.errors[0].column_name, "active")
        self.assertIsNone(report.errors[1].column_name)

    def test_trailing_delimiter_yields_empty_field(self) -> None:
        report = validate_csv("1,", TEXT_PAIR, has_header=False)
        self.assertEqual(report.rows, ((1, None),))


class TestRfc4180Syntax(unittest.TestCase):
    def test_quoted_fields_with_delimiters_newlines_and_escapes(self) -> None:
        raw = 'a,"b"\r\nc'
        buffer = io.StringIO(newline="")
        csv.writer(buffer).writerows([[raw, "1"], ["2", "3"]])
        report = validate_csv(buffer.getvalue(), TEXT_PAIR, has_header=False)
        self.assertEqual(locations(report), [(1, 1, "invalid_type")])
        self.assertEqual(report.errors[0].value, raw)
        self.assertEqual(report.rows, ((2, 3),))

    def test_line_numbers_follow_multiline_fields(self) -> None:
        report = validate_csv('"x\r\ny\nz",1\r\nbad,2\r\n', TEXT_PAIR, has_header=False)
        self.assertEqual([(e.row, e.line) for e in report.errors], [(1, 1), (2, 4)])

    def test_malformed_records_are_reported_and_parsing_resumes(self) -> None:
        cases = [
            ('1,a"b"\n3,4\n', (1, 2, "stray_quote")),
            ('"1"x,2\n3,4\n', (1, 1, "data_after_quote")),
            (' "1",2\n3,4\n', (1, 1, "stray_quote")),
            ("1,2\r3,4\n", (1, 2, "bare_cr")),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                report = validate_csv(text, TEXT_PAIR, has_header=False)
                self.assertEqual(locations(report), [expected])
                self.assertEqual(report.rows, ((3, 4),))
                self.assertEqual(report.row_count, 2)

    def test_unterminated_quote_consumes_rest(self) -> None:
        report = validate_csv('1,2\n3,"4\n5,6\n', TEXT_PAIR, has_header=False)
        self.assertEqual(locations(report), [(2, 2, "unterminated_quote")])
        self.assertEqual(report.errors[0].line, 2)
        self.assertEqual(report.row_count, 2)
        self.assertEqual(report.rows, ((1, 2),))

    def test_final_line_break_is_optional(self) -> None:
        for ending in ("", "\n", "\r\n"):
            with self.subTest(ending=ending):
                report = validate_csv("1,2" + ending, TEXT_PAIR, has_header=False)
                self.assertEqual(report.rows, ((1, 2),))
                self.assertEqual(report.row_count, 1)


class TestDeterminism(unittest.TestCase):
    def test_repeatable_and_immutable(self) -> None:
        text = HEADER + "a,b,c,d\n1,2,1,2024-01-01\n"
        first = validate_csv(text, SCHEMA)
        self.assertEqual(first, validate_csv(text, list(SCHEMA)))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first.row_count = 0  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
