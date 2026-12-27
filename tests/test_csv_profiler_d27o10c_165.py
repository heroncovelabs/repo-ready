import json
import unittest

from repo_ready.csv_profiler_d27o10c_165 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestInference(unittest.TestCase):
    def test_each_type_is_inferred(self):
        text = "i,f,b,d,s\n1,1.5,true,2024-01-02,hello\n2,2,FALSE,2024-02-03,world\n"
        report = profile_csv(text)
        self.assertEqual(_col(report, "i")["type"], "int")
        self.assertEqual(_col(report, "f")["type"], "float")
        self.assertEqual(_col(report, "b")["type"], "bool")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(_col(report, "s")["type"], "string")

    def test_int_counts_as_float_once_column_holds_float(self):
        report = profile_csv("v\n1\n2\n3\n1.5\n")
        col = _col(report, "v")
        self.assertEqual(col["type"], "float")
        self.assertEqual(report["type_drift"], [])

    def test_majority_decides_and_minority_is_drift_with_line(self):
        report = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual(
            report["type_drift"],
            [{"line": 4, "index": 0, "name": "n", "value": "x",
              "found_type": "string", "expected_type": "int"}],
        )

    def test_short_column_still_reports_drift(self):
        report = profile_csv("a\n1\n2\nx\n3")
        self.assertEqual([d["line"] for d in report["type_drift"]], [4])

    def test_tie_between_types_gives_string_without_drift(self):
        report = profile_csv("a\n1\nx\n")
        self.assertEqual(_col(report, "a")["type"], "string")
        self.assertEqual(report["type_drift"], [])

    def test_null_rate_distinct_and_bounds(self):
        report = profile_csv("n,s\n3,b\n,a\n1,b\n  ,\n")
        n = _col(report, "n")
        self.assertEqual(n["null_count"], 2)
        self.assertEqual(n["null_rate"], 0.5)
        self.assertEqual(n["distinct_count"], 2)
        self.assertEqual((n["min"], n["max"]), (1, 3))
        s = _col(report, "s")
        self.assertEqual(s["null_count"], 1)
        self.assertEqual(s["distinct_count"], 2)
        self.assertEqual((s["min"], s["max"]), ("a", "b"))

    def test_float_bounds_include_int_cells(self):
        n = _col(profile_csv("v\n1\n2.5\n-3\n"), "v")
        self.assertEqual((n["min"], n["max"]), (-3.0, 2.5))


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_reported_with_exact_lines(self):
        report = profile_csv("a,b\n1,2\n3\n4,5,6\n7,8\n")
        self.assertEqual(
            report["ragged_rows"],
            [{"line": 3, "expected": 2, "actual": 1},
             {"line": 4, "expected": 2, "actual": 3}],
        )

    def test_short_row_counts_missing_cells_as_null(self):
        report = profile_csv("a,b\n1,2\n3\n")
        self.assertEqual(_col(report, "b")["null_count"], 1)

    def test_blank_lines_are_skipped_but_counted_for_line_numbers(self):
        report = profile_csv("a,b\n\n1,2\n\n3\n")
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["ragged_rows"], [{"line": 5, "expected": 2, "actual": 1}])

    def test_multiline_quoted_field_keeps_start_line(self):
        report = profile_csv('a,b\n"x\ny",1\n3\n')
        self.assertEqual(report["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_names_reported(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["duplicate_headers"],
            [{"name": "id", "indexes": [0, 2], "line": 1}],
        )

    def test_no_duplicates_gives_empty_list(self):
        self.assertEqual(profile_csv("a,b\n1,2\n")["duplicate_headers"], [])


class TestHighNull(unittest.TestCase):
    def test_high_null_columns_use_threshold(self):
        text = "a,b\n1,\n2,\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(report["high_null_columns"], [
            {"index": 1, "name": "b", "null_rate": 2 / 3}])
        self.assertEqual(profile_csv(text, high_null_threshold=0.9)["high_null_columns"], [])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertEqual(report["header"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["ragged_rows"], [])
        self.assertEqual(report["type_drift"], [])

    def test_header_only(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        col = _col(report, "a")
        self.assertEqual((col["null_rate"], col["distinct_count"], col["min"]), (0.0, 0, None))

    def test_only_blank_lines(self):
        self.assertEqual(profile_csv("\n\n")["row_count"], 0)

    def test_all_null_column_is_string(self):
        col = _col(profile_csv("a,b\n,1\n,2\n"), "a")
        self.assertEqual((col["type"], col["null_rate"]), ("string", 1.0))


class TestIsoDates(unittest.TestCase):
    def test_valid_iso_dates_are_dates(self):
        col = _col(profile_csv("d\n2024-02-29\n1999-12-31\n"), "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("1999-12-31", "2024-02-29"))

    def test_impossible_date_is_string(self):
        report = profile_csv("d\n2024-01-01\n2024-01-02\n2023-02-29\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual([d["line"] for d in report["type_drift"]], [4])

    def test_other_date_formats_are_not_iso(self):
        report = profile_csv("d\n2024-01-01\n2024-01-02\n01/02/2024\n")
        self.assertEqual(report["type_drift"][0]["value"], "01/02/2024")
        self.assertEqual(report["type_drift"][0]["found_type"], "string")


class TestDeterminismAndShape(unittest.TestCase):
    TEXT = "z,a,m\n1,x,2024-01-01\n,y,bad\n2.5,z,2024-01-02\n1,2,3,4\n"

    def test_columns_follow_header_order(self):
        report = profile_csv(self.TEXT)
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_report_is_json_serializable_and_repeatable(self):
        first = json.dumps(profile_csv(self.TEXT), sort_keys=True)
        second = json.dumps(profile_csv(self.TEXT), sort_keys=True)
        self.assertEqual(first, second)

    def test_invalid_arguments_rejected(self):
        with self.assertRaises(TypeError):
            profile_csv(None)
        with self.assertRaises(ValueError):
            profile_csv("a", delimiter="")
        with self.assertRaises(ValueError):
            profile_csv("a", high_null_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
