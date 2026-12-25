import json
import unittest

from repo_ready.csv_profiler_d25o4_103 import profile_csv

MIXED = (
    "id,name,score,active,joined\n"
    "1,ann,1.5,true,2024-01-02\n"
    "2,bob,2,false,2024-02-03\n"
    "3,,3.25,TRUE,2024-03-04\n"
)


def column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


class TestMixedTypes(unittest.TestCase):
    def setUp(self) -> None:
        self.report = profile_csv(MIXED)

    def test_dialect_is_comma(self) -> None:
        self.assertEqual(self.report["dialect"], {"delimiter": ",", "quotechar": '"'})

    def test_columns_in_header_order(self) -> None:
        self.assertEqual(
            [c["name"] for c in self.report["columns"]],
            ["id", "name", "score", "active", "joined"],
        )

    def test_int_column(self) -> None:
        self.assertEqual(
            column(self.report, "id"),
            {
                "name": "id",
                "type": "int",
                "non_null": 3,
                "nulls": 0,
                "null_rate": 0.0,
                "distinct": 3,
                "min": 1,
                "max": 3,
            },
        )

    def test_string_column_with_null(self) -> None:
        self.assertEqual(
            column(self.report, "name"),
            {
                "name": "name",
                "type": "string",
                "non_null": 2,
                "nulls": 1,
                "null_rate": 0.333333,
                "distinct": 2,
                "min": "ann",
                "max": "bob",
            },
        )

    def test_float_column_accepts_int_cells(self) -> None:
        col = column(self.report, "score")
        self.assertEqual(col["type"], "float")
        self.assertEqual((col["min"], col["max"]), (1.5, 3.25))
        self.assertEqual(col["nulls"], 0)

    def test_bool_column_has_no_bounds(self) -> None:
        col = column(self.report, "active")
        self.assertEqual(col["type"], "bool")
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])
        self.assertEqual(col["distinct"], 3)

    def test_iso_date_column(self) -> None:
        col = column(self.report, "joined")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2024-01-02", "2024-03-04"))

    def test_no_anomalies_for_clean_input(self) -> None:
        self.assertEqual(self.report["anomalies"], [])

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        self.assertEqual(json.loads(json.dumps(self.report)), self.report)
        self.assertEqual(profile_csv(MIXED), self.report)


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_line_numbers(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            report["anomalies"],
            [
                {"kind": "ragged_row", "line": 3, "detail": "expected 3 fields, got 2"},
                {"kind": "ragged_row", "line": 4, "detail": "expected 3 fields, got 4"},
            ],
        )

    def test_ragged_rows_excluded_from_column_stats(self) -> None:
        report = profile_csv("a,b\n1,2\n9\n")
        col = column(report, "a")
        self.assertEqual(col["non_null"], 1)
        self.assertEqual((col["min"], col["max"]), (1, 1))

    def test_blank_lines_are_skipped_but_counted_in_line_numbers(self) -> None:
        report = profile_csv("a,b\n1,2\n\n3\n")
        self.assertEqual(
            report["anomalies"],
            [{"kind": "ragged_row", "line": 4, "detail": "expected 2 fields, got 1"}],
        )


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reported_on_line_one(self) -> None:
        report = profile_csv("x,y,x\n1,2,3\n")
        self.assertEqual(
            report["anomalies"],
            [{"kind": "duplicate_header", "line": 1, "detail": "header name 'x' occurs 2 times"}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["x", "y", "x"])

    def test_triple_header_reports_two_extra_occurrences(self) -> None:
        report = profile_csv("k,k,k\n1,2,3\n")
        self.assertEqual(
            [a["detail"] for a in report["anomalies"]],
            ["header name 'k' occurs 2 times", "header name 'k' occurs 3 times"],
        )


class TestTypeDrift(unittest.TestCase):
    def test_text_in_integer_column_is_drift_with_exact_line(self) -> None:
        report = profile_csv("n\n1\n2\nabc\n4\n")
        self.assertEqual(
            report["anomalies"],
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "detail": "column 'n' value 'abc' does not fit type int",
                }
            ],
        )
        col = column(report, "n")
        self.assertEqual(col["type"], "int")
        self.assertEqual((col["min"], col["max"]), (1, 4))

    def test_invalid_calendar_date_is_drift(self) -> None:
        report = profile_csv("d\n2024-02-29\n2023-02-29\n")
        col = column(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2024-02-29", "2024-02-29"))
        self.assertEqual([(a["kind"], a["line"]) for a in report["anomalies"]], [("type_drift", 3)])


class TestHighNullColumns(unittest.TestCase):
    def test_column_at_threshold_is_flagged(self) -> None:
        report = profile_csv("a,b\n,1\n,2\n,\n")
        self.assertEqual(
            report["anomalies"],
            [{"kind": "high_null_column", "line": 1, "detail": "column 'a' null rate 1.0"}],
        )
        self.assertEqual(column(report, "a")["type"], "empty")
        self.assertEqual(column(report, "b")["nulls"], 1)

    def test_custom_threshold(self) -> None:
        # Column a: 2 nulls of 3 rows (2/3); column b: 1 null of 3 rows (1/3).
        text = "a,b\n,1\n,2\n3,\n"
        at_two_thirds = profile_csv(text, null_threshold=0.6)
        self.assertEqual(
            [(a["kind"], a["detail"]) for a in at_two_thirds["anomalies"]],
            [("high_null_column", "column 'a' null rate 0.666667")],
        )
        strict = profile_csv(text, null_threshold=0.3)
        self.assertEqual(
            [(a["kind"], a["detail"]) for a in strict["anomalies"]],
            [
                ("high_null_column", "column 'a' null rate 0.666667"),
                ("high_null_column", "column 'b' null rate 0.333333"),
            ],
        )
        lenient = profile_csv(text, null_threshold=0.7)
        self.assertEqual(lenient["anomalies"], [])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        self.assertEqual(
            profile_csv(""),
            {"dialect": {"delimiter": ",", "quotechar": '"'}, "columns": [], "anomalies": []},
        )

    def test_header_only_has_empty_columns(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(
            report["columns"],
            [
                {"name": "a", "type": "empty", "non_null": 0, "nulls": 0, "null_rate": 0.0,
                 "distinct": 0, "min": None, "max": None},
                {"name": "b", "type": "empty", "non_null": 0, "nulls": 0, "null_rate": 0.0,
                 "distinct": 0, "min": None, "max": None},
            ],
        )
        self.assertEqual(report["anomalies"], [])


class TestISODates(unittest.TestCase):
    def test_dates_and_bounds(self) -> None:
        report = profile_csv("when\n2020-12-31\n1999-01-01\n2010-06-15\n")
        col = column(report, "when")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("1999-01-01", "2020-12-31"))
        self.assertEqual(report["anomalies"], [])

    def test_date_mixed_with_numbers_is_tie_resolved_to_narrower_type(self) -> None:
        # One int and one date: the tie goes to the narrower type (int), so
        # the date on line 2 is reported as drift.
        report = profile_csv("v\n2020-01-01\n5\n")
        self.assertEqual(column(report, "v")["type"], "int")
        self.assertEqual(
            report["anomalies"],
            [{"kind": "type_drift", "line": 2,
              "detail": "column 'v' value '2020-01-01' does not fit type int"}],
        )


class TestInputValidation(unittest.TestCase):
    def test_non_string_text_raises(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(None)  # type: ignore[arg-type]

    def test_threshold_out_of_range_raises(self) -> None:
        for bad in (-0.1, 1.01):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv("a\n1\n", null_threshold=bad)

    def test_threshold_wrong_type_raises(self) -> None:
        for bad in ("0.5", True, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                profile_csv("a\n1\n", null_threshold=bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
