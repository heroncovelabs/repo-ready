import json
import unittest

from repo_ready.csv_profiler_d27o9b_127 import DEFAULT_HIGH_NULL_THRESHOLD, profile_csv


def column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


class TestMixedTypes(unittest.TestCase):
    TEXT = (
        "id,name,score,active,joined\n"
        "1,ann,2.5,true,2024-01-02\n"
        "2,bob,3,no,2024-02-03\n"
    )

    def test_infers_each_column_type_and_bounds(self) -> None:
        report = profile_csv(self.TEXT)
        self.assertEqual(
            [(c["name"], c["index"], c["type"]) for c in report["columns"]],
            [
                ("id", 0, "int"),
                ("name", 1, "string"),
                ("score", 2, "float"),
                ("active", 3, "bool"),
                ("joined", 4, "iso_date"),
            ],
        )
        self.assertEqual(column(report, "id")["min"], 1)
        self.assertEqual(column(report, "id")["max"], 2)
        self.assertEqual(column(report, "name")["min"], "ann")
        self.assertEqual(column(report, "name")["max"], "bob")
        self.assertEqual(column(report, "score")["min"], 2.5)
        self.assertEqual(column(report, "score")["max"], 3.0)
        self.assertIsNone(column(report, "active")["min"])
        self.assertIsNone(column(report, "active")["max"])
        self.assertEqual(column(report, "joined")["min"], "2024-01-02")
        self.assertEqual(column(report, "joined")["max"], "2024-02-03")

    def test_null_and_distinct_counts(self) -> None:
        report = profile_csv(self.TEXT)
        name = column(report, "name")
        self.assertEqual(name["null_count"], 0)
        self.assertEqual(name["null_rate"], 0.0)
        self.assertEqual(name["distinct_count"], 2)
        self.assertEqual(report["anomalies"], [])
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["data_row_count"], 2)

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        first = profile_csv(self.TEXT)
        self.assertEqual(first, profile_csv(self.TEXT))
        self.assertEqual(json.loads(json.dumps(first)), first)

    def test_quoted_field_with_delimiter(self) -> None:
        report = profile_csv('a,b\n"x, y",2\n')
        self.assertEqual(column(report, "a")["type"], "string")
        self.assertEqual(column(report, "a")["max"], "x, y")


class TestDialect(unittest.TestCase):
    def test_semicolon_delimiter_detected(self) -> None:
        report = profile_csv("a;b\n1;2\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(column(report, "b")["type"], "int")

    def test_comma_is_default(self) -> None:
        self.assertEqual(profile_csv("a,b\n1,2\n")["dialect"]["delimiter"], ",")

    def test_quotechar_and_terminator(self) -> None:
        dialect = profile_csv("a\n1\n")["dialect"]
        self.assertEqual(dialect["quotechar"], '"')
        self.assertEqual(dialect["lineterminator"], "\\n")


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_lines(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n4,5,6\n")
        self.assertEqual(
            report["anomalies"],
            [
                {"kind": "ragged_row", "line": 3, "detail": "expected 2 fields, got 1"},
                {"kind": "ragged_row", "line": 4, "detail": "expected 2 fields, got 3"},
            ],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["data_row_count"], 1)
        self.assertEqual(column(report, "a")["distinct_count"], 1)

    def test_line_after_multiline_quoted_record(self) -> None:
        report = profile_csv('a,b\n"x\ny",2\n3\n')
        self.assertEqual(
            report["anomalies"],
            [{"kind": "ragged_row", "line": 4, "detail": "expected 2 fields, got 1"}],
        )

    def test_blank_lines_are_skipped_but_counted_in_lines(self) -> None:
        report = profile_csv("a,b\n\n1,2\n3\n")
        self.assertEqual(report["anomalies"][0]["line"], 4)
        self.assertEqual(report["data_row_count"], 1)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reported_at_line_one(self) -> None:
        report = profile_csv("x,y,x\n1,2,3\n")
        self.assertEqual(
            report["anomalies"],
            [{"kind": "duplicate_header", "line": 1, "detail": "header 'x' occurs 2 times"}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["x", "y", "x"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])


class TestNullsAndTypeDrift(unittest.TestCase):
    def test_high_null_column(self) -> None:
        report = profile_csv("a,b\n,1\n,2\n3,\n")
        a = column(report, "a")
        self.assertEqual(a["null_count"], 2)
        self.assertEqual(a["null_rate"], 0.666667)
        self.assertEqual(a["type"], "int")
        self.assertEqual((a["min"], a["max"], a["distinct_count"]), (3, 3, 1))
        self.assertEqual(
            report["anomalies"],
            [{"kind": "high_null_column", "line": 1, "detail": "column 'a' null rate 0.666667"}],
        )
        self.assertEqual(column(report, "b")["null_rate"], 0.333333)

    def test_whitespace_only_cell_is_null(self) -> None:
        report = profile_csv("a\n  \n5\n")
        self.assertEqual(column(report, "a")["null_count"], 1)

    def test_threshold_boundary_is_inclusive(self) -> None:
        text = "a,b\n,1\n2,2\n"
        self.assertEqual(DEFAULT_HIGH_NULL_THRESHOLD, 0.5)
        self.assertEqual(profile_csv(text)["anomalies"][0]["kind"], "high_null_column")
        self.assertEqual(profile_csv(text, high_null_threshold=0.5)["anomalies"][0]["kind"], "high_null_column")
        self.assertEqual(profile_csv(text, high_null_threshold=0.51)["anomalies"], [])

    def test_type_drift_with_line_number(self) -> None:
        report = profile_csv("n\n1\n2\nfoo\n4\n")
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(
            report["anomalies"],
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "detail": "column 'n' expected int, got string: 'foo'",
                }
            ],
        )

    def test_invalid_iso_date_is_string(self) -> None:
        report = profile_csv("d\n2024-01-01\n2024-02-30\n")
        self.assertEqual(column(report, "d")["type"], "string")
        self.assertEqual(report["anomalies"], [])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])
        self.assertEqual(report["row_count"], 0)

    def test_only_blank_lines(self) -> None:
        self.assertEqual(profile_csv("\n\n")["columns"], [])

    def test_header_only_has_empty_columns(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(column(report, "a")["type"], "empty")
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertIsNone(column(report, "a")["min"])
        self.assertEqual(report["data_row_count"], 0)


class TestISODates(unittest.TestCase):
    def test_iso_date_column_bounds_and_nulls(self) -> None:
        report = profile_csv('when\n2023-12-31\n""\n2024-01-15\n')
        when = column(report, "when")
        self.assertEqual(when["type"], "iso_date")
        self.assertEqual(when["null_count"], 1)
        self.assertEqual(when["null_rate"], 0.333333)
        self.assertEqual(when["distinct_count"], 2)
        self.assertEqual(when["min"], "2023-12-31")
        self.assertEqual(when["max"], "2024-01-15")

    def test_non_iso_date_format_is_string(self) -> None:
        self.assertEqual(column(profile_csv("d\n01/02/2024\n"), "d")["type"], "string")


class TestValidation(unittest.TestCase):
    def test_text_must_be_str(self) -> None:
        for bad in (None, b"a,b\n", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                profile_csv(bad)  # type: ignore[arg-type]

    def test_threshold_must_be_number_in_range(self) -> None:
        for bad in (1.5, -0.1, True, "0.5", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv("a\n1\n", high_null_threshold=bad)  # type: ignore[arg-type]


class TestEdgeCases(unittest.TestCase):
    def test_duplicate_header_three_times_reports_each_extra(self) -> None:
        report = profile_csv("x,x,x\n1,2,3\n")
        self.assertEqual(
            [(a["line"], a["detail"]) for a in report["anomalies"]],
            [
                (1, "header 'x' occurs 2 times"),
                (1, "header 'x' occurs 3 times"),
            ],
        )

    def test_ragged_last_line_without_trailing_newline(self) -> None:
        report = profile_csv("a,b\n1,2\n3,4,5")
        self.assertEqual(
            report["anomalies"],
            [{"kind": "ragged_row", "line": 3, "detail": "expected 2 fields, got 3"}],
        )

    def test_bool_column_with_null_has_no_bounds(self) -> None:
        report = profile_csv('f\ntrue\n""\nFalse\n')
        f = column(report, "f")
        self.assertEqual(f["type"], "bool")
        self.assertEqual(f["null_count"], 1)
        self.assertEqual(f["distinct_count"], 2)
        self.assertIsNone(f["min"])
        self.assertIsNone(f["max"])
        self.assertEqual(report["anomalies"], [])

    def test_int_and_float_mix_is_float_without_drift(self) -> None:
        report = profile_csv("v\n1\n2.5\n3\n")
        v = column(report, "v")
        self.assertEqual(v["type"], "float")
        self.assertEqual(v["min"], 1.0)
        self.assertEqual(v["max"], 3.0)
        self.assertEqual(report["anomalies"], [])

    def test_majority_type_wins_and_minority_value_drifts(self) -> None:
        report = profile_csv("n\n1\n2\n3\nfoo\n")
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(
            report["anomalies"],
            [
                {
                    "kind": "type_drift",
                    "line": 5,
                    "detail": "column 'n' expected int, got string: 'foo'",
                }
            ],
        )

    def test_all_null_column_is_empty_and_high_null(self) -> None:
        report = profile_csv("a,b\n,\n,\n")
        self.assertEqual(column(report, "a")["type"], "empty")
        self.assertEqual(column(report, "a")["null_rate"], 1.0)
        self.assertEqual(
            [a["detail"] for a in report["anomalies"]],
            ["column 'a' null rate 1.0", "column 'b' null rate 1.0"],
        )


if __name__ == "__main__":
    unittest.main()
