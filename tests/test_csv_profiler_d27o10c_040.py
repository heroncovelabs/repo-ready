import json
import unittest

from repo_ready.csv_profiler_d27o10c_040 import infer_cell_type, profile_csv


def _col(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


class TestInferCellType(unittest.TestCase):
    def test_each_type(self) -> None:
        self.assertEqual(infer_cell_type("42"), "int")
        self.assertEqual(infer_cell_type("-3"), "int")
        self.assertEqual(infer_cell_type("1.5"), "float")
        self.assertEqual(infer_cell_type("1e3"), "float")
        self.assertEqual(infer_cell_type("True"), "bool")
        self.assertEqual(infer_cell_type("2024-02-29"), "iso_date")
        self.assertEqual(infer_cell_type("hello"), "string")

    def test_invalid_dates_and_non_finite_are_strings(self) -> None:
        self.assertEqual(infer_cell_type("2024-02-30"), "string")
        self.assertEqual(infer_cell_type("20240101"), "int")
        self.assertEqual(infer_cell_type("inf"), "string")
        self.assertEqual(infer_cell_type("1e999"), "string")


class TestMixedTypes(unittest.TestCase):
    def test_dominant_int_and_drift_line(self) -> None:
        report = profile_csv("a\n1\n2\nx\n3\n")
        col = _col(report, "a")
        self.assertEqual(col["type"], "int")
        self.assertEqual((col["min"], col["max"]), (1, 3))
        self.assertEqual(
            report["type_drift"],
            [{"line": 4, "position": 1, "column": "a", "value": "x", "expected_type": "int"}],
        )

    def test_int_counts_as_float_once_column_holds_float(self) -> None:
        report = profile_csv("v\n1\n2\n2.5\n")
        col = _col(report, "v")
        self.assertEqual(col["type"], "float")
        self.assertEqual((col["min"], col["max"]), (1.0, 2.5))
        self.assertEqual(report["type_drift"], [])

    def test_int_in_float_column_is_not_drift_but_string_is(self) -> None:
        report = profile_csv("v\n1.5\n7\nabc\n2.5\n")
        self.assertEqual(_col(report, "v")["type"], "float")
        self.assertEqual([d["line"] for d in report["type_drift"]], [4])

    def test_bool_column_has_no_bounds(self) -> None:
        report = profile_csv("flag\ntrue\nFALSE\ntrue\n")
        col = _col(report, "flag")
        self.assertEqual(col["type"], "bool")
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])
        self.assertEqual(col["distinct_count"], 2)

    def test_string_column_bounds_are_lexicographic(self) -> None:
        report = profile_csv("name\nbob\nalice\ncarol\n")
        col = _col(report, "name")
        self.assertEqual(col["type"], "string")
        self.assertEqual((col["min"], col["max"]), ("alice", "carol"))

    def test_tie_goes_to_first_seen_type(self) -> None:
        report = profile_csv("c\nx\n1\n")
        self.assertEqual(_col(report, "c")["type"], "string")
        self.assertEqual([d["value"] for d in report["type_drift"]], ["1"])

    def test_short_column_drift_is_reported(self) -> None:
        report = profile_csv("a\n1\n2\nx\n3\n")
        self.assertEqual([d["line"] for d in report["type_drift"]], [4])

    def test_null_and_distinct_counts(self) -> None:
        report = profile_csv("a,b\n1,\n1,x\n,x\n2,x\n")
        a = _col(report, "a")
        self.assertEqual(a["null_count"], 1)
        self.assertEqual(a["null_rate"], 0.25)
        self.assertEqual(a["distinct_count"], 2)
        b = _col(report, "b")
        self.assertEqual(b["null_count"], 1)
        self.assertEqual(b["distinct_count"], 1)
        self.assertEqual(b["type"], "string")

    def test_quoted_multiline_drift_uses_record_start_line(self) -> None:
        report = profile_csv('a,b\n1,"x\ny"\nzz,2\n')
        drift = [d for d in report["type_drift"] if d["column"] == "a"]
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_reported_with_line(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            report["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_ragged_rows_excluded_from_column_stats(self) -> None:
        report = profile_csv("a,b\n1,2\n5\n")
        self.assertEqual(report["row_count"], 1)
        self.assertEqual(_col(report, "a")["null_count"], 0)

    def test_ragged_row_not_flagged_as_drift(self) -> None:
        report = profile_csv("a,b\n1,2\nx\n")
        self.assertEqual(report["type_drift"], [])

    def test_blank_lines_are_skipped_but_keep_line_numbers(self) -> None:
        report = profile_csv("a,b\n1,2\n\n4\n")
        self.assertEqual(report["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_headers_reported_with_positions(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(report["duplicate_headers"], [{"name": "id", "positions": [1, 3]}])

    def test_unique_headers_not_reported(self) -> None:
        report = profile_csv("id,name\n1,a\n")
        self.assertEqual(report["duplicate_headers"], [])

    def test_duplicate_columns_still_profiled_in_order(self) -> None:
        report = profile_csv("x,y,x\n1,a,2\n")
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3])
        self.assertEqual([c["name"] for c in report["columns"]], ["x", "y", "x"])


class TestHighNullColumns(unittest.TestCase):
    def test_high_null_column_reported(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(
            report["high_null_columns"],
            [{"position": 2, "name": "b", "null_rate": round(2 / 3, 6)}],
        )

    def test_threshold_is_strict_and_configurable(self) -> None:
        text = "a,b\n1,\n2,x\n"
        self.assertEqual(profile_csv(text)["high_null_columns"], [])
        report = profile_csv(text, high_null_threshold=0.4)
        self.assertEqual([c["name"] for c in report["high_null_columns"]], ["b"])

    def test_invalid_threshold_rejected(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["type_drift"], [])
        self.assertEqual(report["ragged_rows"], [])

    def test_whitespace_only_lines(self) -> None:
        report = profile_csv("\n\n")
        self.assertEqual(report["columns"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        col = _col(report, "a")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 0.0)
        self.assertIsNone(col["min"])

    def test_all_null_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        col = _col(report, "b")
        self.assertEqual(col["null_count"], 2)
        self.assertEqual(col["null_rate"], 1.0)
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["distinct_count"], 0)
        self.assertEqual([c["name"] for c in report["high_null_columns"]], ["b"])


class TestIsoDates(unittest.TestCase):
    def test_iso_date_column_bounds(self) -> None:
        report = profile_csv("d\n2024-03-01\n2023-12-31\n2024-01-15\n")
        col = _col(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-12-31", "2024-03-01"))

    def test_invalid_calendar_date_is_drift(self) -> None:
        report = profile_csv("d\n2024-01-01\n2024-02-30\n2024-01-02\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(
            report["type_drift"],
            [{"line": 3, "position": 1, "column": "d", "value": "2024-02-30",
              "expected_type": "iso_date"}],
        )

    def test_date_mixed_with_int_is_drift(self) -> None:
        report = profile_csv("d\n2024-01-01\n2024-01-02\n20240103\n")
        self.assertEqual([d["line"] for d in report["type_drift"]], [4])


class TestDeterminism(unittest.TestCase):
    SAMPLE = (
        "id;when;amount;id\n"
        "1;2024-01-01;1.5;a\n"
        "2;2024-01-02;;b\n"
        "x;2024-13-01;3;c\n"
        "4;2024-01-04\n"
    )

    def test_report_is_json_serializable_and_stable(self) -> None:
        first = profile_csv(self.SAMPLE)
        second = profile_csv(self.SAMPLE)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        json.dumps(first)

    def test_delimiter_detected(self) -> None:
        self.assertEqual(profile_csv(self.SAMPLE)["delimiter"], ";")
        self.assertEqual(profile_csv("a,b,c\n1,2,3\n")["delimiter"], ",")

    def test_columns_follow_header_order(self) -> None:
        report = profile_csv(self.SAMPLE)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "when", "amount", "id"])
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4])

    def test_full_report_shape(self) -> None:
        report = profile_csv(self.SAMPLE)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["ragged_rows"], [{"line": 5, "expected": 4, "actual": 2}])
        self.assertEqual(report["duplicate_headers"], [{"name": "id", "positions": [1, 4]}])
        self.assertEqual(
            report["type_drift"],
            [
                {"line": 4, "position": 1, "column": "id", "value": "x",
                 "expected_type": "int"},
                {"line": 4, "position": 2, "column": "when", "value": "2024-13-01",
                 "expected_type": "iso_date"},
            ],
        )


if __name__ == "__main__":
    unittest.main()
