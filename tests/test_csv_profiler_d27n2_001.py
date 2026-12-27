import json
import unittest

from repo_ready.csv_profiler_d27n2_001 import (
    classify_value,
    detect_delimiter,
    profile_csv,
    profile_to_json,
)


def column(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class TestInference(unittest.TestCase):
    def test_mixed_types_per_column(self):
        text = "i,f,b,d,s\n1,1.5,true,2024-01-02,alpha\n2,2.0,False,2024-01-03,beta\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "i")["type"], "int")
        self.assertEqual(column(report, "f")["type"], "float")
        self.assertEqual(column(report, "b")["type"], "bool")
        self.assertEqual(column(report, "d")["type"], "iso_date")
        self.assertEqual(column(report, "s")["type"], "string")
        self.assertEqual(report["findings"]["type_drift"], [])

    def test_int_counts_as_float_once_column_holds_float(self):
        report = profile_csv("x\n1\n2.5\n3\n")
        col = column(report, "x")
        self.assertEqual(col["type"], "float")
        self.assertEqual(report["findings"]["type_drift"], [])
        self.assertEqual(col["min"], 1.0)
        self.assertEqual(col["max"], 3.0)

    def test_classify_value_rejects_non_finite_and_bad_dates(self):
        self.assertEqual(classify_value("1e400"), "string")
        self.assertEqual(classify_value("nan"), "string")
        self.assertEqual(classify_value("2024-02-30"), "string")
        self.assertEqual(classify_value("+12"), "int")
        self.assertEqual(classify_value("-.5e3"), "float")

    def test_null_rate_distinct_and_bounds(self):
        report = profile_csv("n,s\n3,b\n,a\n1,b\n 7 ,\n")
        n = column(report, "n")
        self.assertEqual(n["row_count"], 4)
        self.assertEqual(n["null_count"], 1)
        self.assertEqual(n["null_rate"], 0.25)
        self.assertEqual(n["distinct_count"], 3)
        self.assertEqual((n["min"], n["max"]), (1, 7))
        s = column(report, "s")
        self.assertEqual(s["null_count"], 1)
        self.assertEqual(s["distinct_count"], 2)
        self.assertEqual((s["min"], s["max"]), ("a", "b"))

    def test_iso_date_bounds_and_invalid_date_is_string(self):
        report = profile_csv("d\n2024-03-01\n2023-12-31\n")
        d = column(report, "d")
        self.assertEqual(d["type"], "iso_date")
        self.assertEqual((d["min"], d["max"]), ("2023-12-31", "2024-03-01"))
        bad = profile_csv("d\n2024-01-01\n2024-02-30\n")
        self.assertEqual(column(bad, "d")["type"], "iso_date")
        self.assertEqual(len(bad["findings"]["type_drift"]), 1)
        self.assertEqual(bad["findings"]["type_drift"][0]["line"], 3)


class TestDriftLines(unittest.TestCase):
    def test_drift_in_full_column_reports_exact_line(self):
        report = profile_csv("v\n1\n2\nx\n3\n")
        self.assertEqual(column(report, "v")["type"], "int")
        drift = report["findings"]["type_drift"]
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["value"], "x")
        self.assertEqual(drift[0]["expected"], "int")
        self.assertEqual(drift[0]["observed"], "string")

    def test_drift_in_short_column_is_reported(self):
        # Two rows only: the single non-int cell is still drift.
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(column(report, "v")["type"], "int")
        self.assertEqual([d["line"] for d in report["findings"]["type_drift"]], [3])

    def test_drift_is_not_reported_for_missing_cells(self):
        report = profile_csv("a,b\n1,2\n3\n")
        self.assertEqual(report["findings"]["type_drift"], [])
        self.assertEqual(report["findings"]["ragged_rows"][0]["line"], 3)

    def test_tie_goes_to_type_seen_first(self):
        report = profile_csv("v\nx\n1\n")
        self.assertEqual(column(report, "v")["type"], "string")
        self.assertEqual([d["line"] for d in report["findings"]["type_drift"]], [3])

    def test_drift_lines_are_reported_across_columns_in_line_order(self):
        report = profile_csv("a,b\n1,x\nq,2\n3,4\n")
        drift = report["findings"]["type_drift"]
        self.assertEqual([(d["line"], d["column"]) for d in drift], [(2, "b"), (3, "a")])


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_have_exact_lines(self):
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["findings"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_short_row_missing_cells_are_empty_cells(self):
        report = profile_csv("a,b,c\n1,2,3\n4,5\n")
        self.assertEqual(column(report, "c")["empty_lines"], [3])
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_blank_lines_are_skipped_but_counted_in_line_numbers(self):
        report = profile_csv("a,b\n\n1,2\n\n3\n")
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["findings"]["ragged_rows"], [{"line": 5, "expected": 2, "actual": 1}])
        self.assertEqual(column(report, "b")["empty_lines"], [5])

    def test_quoted_multiline_field_keeps_start_line(self):
        report = profile_csv('a,b\n"x\ny",1\n2,\n')
        self.assertEqual(column(report, "b")["empty_lines"], [4])
        self.assertEqual(report["findings"]["ragged_rows"], [])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_headers_report_header_line_and_columns(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["findings"]["duplicate_headers"],
            [{"name": "id", "header_line": 1, "columns": [0, 2]}],
        )

    def test_duplicate_header_line_after_blank_line(self):
        report = profile_csv("\nx,x\n1,2\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(report["findings"]["duplicate_headers"][0]["header_line"], 2)

    def test_both_duplicate_columns_are_profiled_in_order(self):
        report = profile_csv("k,k\n1,a\n")
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1])
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "string"])


class TestHighNull(unittest.TestCase):
    def test_high_null_column_lists_header_and_all_empty_lines(self):
        report = profile_csv("a,b\n1,\n2,\n3,x\n4\n")
        self.assertEqual(
            report["findings"]["high_null_columns"],
            [
                {
                    "column": "b",
                    "index": 1,
                    "header_line": 1,
                    "null_rate": 0.75,
                    "empty_lines": [2, 3, 5],
                }
            ],
        )

    def test_threshold_is_inclusive_and_configurable(self):
        text = "a,b\n1,\n2,3\n"  # column b: 1 of 2 cells empty, exactly 0.5
        self.assertEqual(len(profile_csv(text)["findings"]["high_null_columns"]), 1)
        self.assertEqual(profile_csv(text, high_null_threshold=0.6)["findings"]["high_null_columns"], [])

    def test_header_only_input_is_not_high_null(self):
        report = profile_csv("a,b\n", high_null_threshold=0.0)
        self.assertEqual(report["findings"]["high_null_columns"], [])

    def test_invalid_threshold_is_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertIsNone(report["header_line"])
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["findings"]["type_drift"], [])

    def test_only_blank_lines(self):
        self.assertEqual(profile_csv("\n\r\n\n")["column_count"], 0)

    def test_header_only(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual((column(report, "a")["min"], column(report, "a")["max"]), (None, None))

    def test_all_empty_column_is_string_with_full_null_rate(self):
        report = profile_csv("a,b\n1,\n2,\n")
        b = column(report, "b")
        self.assertEqual(b["type"], "string")
        self.assertEqual(b["null_rate"], 1.0)
        self.assertEqual(b["empty_lines"], [2, 3])


class TestDialectAndDeterminism(unittest.TestCase):
    def test_detects_semicolon_and_tab(self):
        self.assertEqual(detect_delimiter("a;b;c\n1;2;3\n"), ";")
        self.assertEqual(detect_delimiter("a\tb\n1\t2\n"), "\t")
        self.assertEqual(detect_delimiter("a,b\n1,2\n"), ",")
        self.assertEqual(profile_csv("a;b\n1;2\n")["dialect"]["delimiter"], ";")

    def test_explicit_delimiter_overrides_detection(self):
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report["dialect"]["delimiter"], "|")
        self.assertEqual(report["column_count"], 2)

    def test_columns_in_header_order(self):
        report = profile_csv("zeta,alpha,mid\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["zeta", "alpha", "mid"])

    def test_report_is_json_serializable_and_stable(self):
        text = 'a,b,c\n1,2.5,2024-01-01\n,x,\n"q\nr",true\n'
        first = profile_to_json(profile_csv(text))
        second = profile_to_json(profile_csv(text))
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first)["header_line"], 1)

    def test_rejects_non_string_input(self):
        with self.assertRaises(TypeError):
            profile_csv(b"a\n1\n")


if __name__ == "__main__":
    unittest.main()
