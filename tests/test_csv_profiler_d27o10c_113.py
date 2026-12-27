import json
import unittest

from repo_ready.csv_profiler_d27o10c_113 import profile_csv

MIXED = "id,score,ok,when\n1,1.5,true,2024-01-02\n2,,false,2024-02-03\n"


def column(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestColumnInference(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        report = profile_csv(MIXED)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(
            [c["name"] for c in report["columns"]], ["id", "score", "ok", "when"]
        )
        self.assertEqual(column(report, "id")["type"], "int")
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 2))
        self.assertEqual(column(report, "score")["type"], "float")
        self.assertEqual(column(report, "score")["null_count"], 1)
        self.assertEqual(column(report, "score")["null_rate"], 0.5)
        self.assertEqual(column(report, "ok")["type"], "bool")
        self.assertEqual(column(report, "ok")["distinct_count"], 2)
        self.assertEqual(column(report, "when")["type"], "iso_date")
        self.assertEqual(column(report, "when")["min"], "2024-01-02")
        self.assertEqual(column(report, "when")["max"], "2024-02-03")

    def test_int_and_float_widen_to_float(self) -> None:
        report = profile_csv("v\n1\n2.5\n")
        self.assertEqual(column(report, "v")["type"], "float")
        self.assertEqual((column(report, "v")["min"], column(report, "v")["max"]), (1.0, 2.5))

    def test_mixed_text_is_string(self) -> None:
        report = profile_csv("v\nabc\n12\n")
        self.assertEqual(column(report, "v")["type"], "string")
        self.assertEqual((column(report, "v")["min"], column(report, "v")["max"]), ("12", "abc"))

    def test_all_null_column_is_empty(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        b = column(report, "b")
        self.assertEqual(b["type"], "empty")
        self.assertEqual(b["null_count"], 2)
        self.assertEqual(b["null_rate"], 1.0)
        self.assertIsNone(b["min"])
        self.assertIsNone(b["max"])
        self.assertEqual(b["distinct_count"], 0)

    def test_distinct_counts(self) -> None:
        report = profile_csv("c\nx\nx\ny\n")
        self.assertEqual(column(report, "c")["distinct_count"], 2)

    def test_invalid_iso_date_is_string(self) -> None:
        report = profile_csv("d\n2024-02-30\n2024-01-01\n")
        self.assertEqual(column(report, "d")["type"], "string")

    def test_leap_day_is_iso_date(self) -> None:
        report = profile_csv("d\n2024-02-29\n")
        self.assertEqual(column(report, "d")["type"], "iso_date")

    def test_header_names_are_stripped(self) -> None:
        report = profile_csv(" a , b \n1,2\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_have_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = [a for a in report["anomalies"] if a["kind"] == "ragged_row"]
        self.assertEqual(
            ragged,
            [
                {"kind": "ragged_row", "line": 3, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 3)

    def test_duplicate_headers_reported_on_header_line(self) -> None:
        report = profile_csv("x,y,x\n1,2,3\n")
        self.assertEqual(
            report["anomalies"],
            [{"kind": "duplicate_header", "line": 1, "column": "x", "count": 2}],
        )

    def test_high_null_column_flagged_above_threshold(self) -> None:
        text = "a,b\n1,\n2,\n3,9\n"
        report = profile_csv(text)
        flagged = [a for a in report["anomalies"] if a["kind"] == "high_null_column"]
        self.assertEqual(
            flagged,
            [{"kind": "high_null_column", "line": 1, "column": "b", "null_rate": 0.666667}],
        )

    def test_high_null_threshold_boundary_is_exclusive(self) -> None:
        text = "a,b\n1,x\n,y\n"
        self.assertEqual(
            [a for a in profile_csv(text)["anomalies"] if a["kind"] == "high_null_column"],
            [],
        )
        flagged = [
            a
            for a in profile_csv(text, high_null_threshold=0.4)["anomalies"]
            if a["kind"] == "high_null_column"
        ]
        self.assertEqual(flagged, [{"kind": "high_null_column", "line": 1, "column": "a", "null_rate": 0.5}])

    def test_type_drift_with_exact_line(self) -> None:
        text = "n\n1\n2\nabc\n4\n5\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "n")["type"], "string")
        self.assertEqual(
            [a for a in report["anomalies"] if a["kind"] == "type_drift"],
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "column": "n",
                    "expected": "int",
                    "actual": "string",
                    "value": "abc",
                }
            ],
        )

    def test_type_drift_flags_minority_value(self) -> None:
        text = "d\n2024-01-01\n2024-01-02\n2024-01-03\nnot-a-date\n"
        report = profile_csv(text)
        drift = [a for a in report["anomalies"] if a["kind"] == "type_drift"]
        self.assertEqual(
            drift,
            [
                {
                    "kind": "type_drift",
                    "line": 5,
                    "column": "d",
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "not-a-date",
                }
            ],
        )

    def test_float_column_accepts_ints(self) -> None:
        report = profile_csv("v\n1.5\n2\n3.25\n")
        self.assertEqual(column(report, "v")["type"], "float")
        self.assertEqual([a for a in report["anomalies"] if a["kind"] == "type_drift"], [])

    def test_anomalies_sorted_by_line(self) -> None:
        text = "a,a\n1,2,3\n"
        kinds = [(a["line"], a["kind"]) for a in profile_csv(text)["anomalies"]]
        self.assertEqual(kinds, [(1, "duplicate_header"), (2, "ragged_row")])


class TestEdgeCases(unittest.TestCase):
    def test_negative_numbers_give_numeric_min_max(self) -> None:
        report = profile_csv("v\n10\n-3\n9\n")
        self.assertEqual(column(report, "v")["type"], "int")
        self.assertEqual((column(report, "v")["min"], column(report, "v")["max"]), (-3, 10))

    def test_duplicate_header_and_high_null_apply_together(self) -> None:
        text = "a,a\n1,\n2,\n"
        kinds = sorted(a["kind"] for a in profile_csv(text)["anomalies"])
        self.assertEqual(kinds, ["duplicate_header", "high_null_column"])

    def test_ragged_only_data_row(self) -> None:
        report = profile_csv("a,b\n1\n")
        self.assertEqual(report["row_count"], 1)
        self.assertEqual(
            report["anomalies"],
            [{"kind": "ragged_row", "line": 2, "expected": 2, "actual": 1}],
        )
        self.assertEqual(column(report, "a")["null_count"], 0)

    def test_last_row_is_drift(self) -> None:
        report = profile_csv("n\n1\n2\nx\n")
        drift = [a for a in report["anomalies"] if a["kind"] == "type_drift"]
        self.assertEqual([a["line"] for a in drift], [4])


class TestDialectAndDeterminism(unittest.TestCase):
    def test_semicolon_dialect_detected(self) -> None:
        report = profile_csv("a;b;c\n1;2;3\n4;5;6\n7;8;9\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(len(report["columns"]), 3)

    def test_default_dialect_is_comma(self) -> None:
        self.assertEqual(profile_csv("a,b\n1,2\n")["dialect"]["delimiter"], ",")

    def test_quoted_field_with_delimiter(self) -> None:
        report = profile_csv('name,n\n"a,b",1\n')
        self.assertEqual(column(report, "name")["distinct_count"], 1)
        self.assertEqual(column(report, "name")["min"], "a,b")

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        first = profile_csv(MIXED)
        second = profile_csv(MIXED)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        self.assertEqual(json.loads(json.dumps(first)), first)


class TestEmptyAndErrors(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])
        self.assertEqual(report["row_count"], 0)

    def test_whitespace_only_text(self) -> None:
        self.assertEqual(profile_csv("   \n")["columns"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["type"] for c in report["columns"]], ["empty", "empty"])
        self.assertEqual(column(report, "a")["null_rate"], 0.0)

    def test_non_string_text_raises(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n")  # type: ignore[arg-type]

    def test_bad_threshold_raises(self) -> None:
        for bad in (-0.1, 1.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv("a\n1\n", high_null_threshold=bad)
        for bad in ("0.5", True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                profile_csv("a\n1\n", high_null_threshold=bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
