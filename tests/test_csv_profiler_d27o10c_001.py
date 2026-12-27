import json
import unittest

from repo_ready.csv_profiler_d27o10c_001 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestInference(unittest.TestCase):
    def test_mixed_types_per_column(self):
        text = "i,f,b,d,s\n1,1.5,true,2020-01-01,apple\n2,2.5,FALSE,2020-02-01,pear\n"
        report = profile_csv(text)
        self.assertEqual(_col(report, "i")["type"], "int")
        self.assertEqual(_col(report, "f")["type"], "float")
        self.assertEqual(_col(report, "b")["type"], "bool")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(_col(report, "s")["type"], "string")

    def test_int_counts_as_float_once_column_holds_float(self):
        report = profile_csv("v\n1\n2.5\n3\n")
        col = _col(report, "v")
        self.assertEqual(col["type"], "float")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_int_bounds_are_ints_and_float_bounds_are_floats(self):
        report = profile_csv("i,f\n5,-1.5\n-2,4\n")
        self.assertEqual((_col(report, "i")["min"], _col(report, "i")["max"]), (-2, 5))
        self.assertEqual((_col(report, "f")["min"], _col(report, "f")["max"]), (-1.5, 4.0))
        self.assertIsInstance(_col(report, "f")["max"], float)

    def test_null_rate_and_distinct_count(self):
        report = profile_csv("a,b\nx,\nx,1\n  ,2\ny,\n")
        col = _col(report, "a")
        self.assertEqual(col["null_count"], 1)
        self.assertEqual(col["non_null_count"], 3)
        self.assertEqual(col["null_rate"], 0.25)
        self.assertEqual(col["distinct_count"], 2)

    def test_short_row_cells_count_as_null(self):
        report = profile_csv("a,b\n1,x\n2\n3,y\n")
        self.assertEqual(_col(report, "b")["null_count"], 1)
        self.assertEqual(_col(report, "a")["null_count"], 0)

    def test_string_bounds_are_lexicographic(self):
        report = profile_csv("s\nbanana\napple\ncherry\n")
        self.assertEqual((_col(report, "s")["min"], _col(report, "s")["max"]), ("apple", "cherry"))

    def test_bool_column_has_no_bounds(self):
        col = _col(profile_csv("b\ntrue\nfalse\n"), "b")
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])

    def test_nan_and_infinity_are_strings(self):
        report = profile_csv("v\n1.0\n2.0\n3.0\nnan\n1e400\n")
        self.assertEqual(_col(report, "v")["type"], "float")
        self.assertEqual([d["line"] for d in report["anomalies"]["type_drift"]], [5, 6])
        json.dumps(report, allow_nan=False)


class TestTypeDrift(unittest.TestCase):
    def test_short_column_stray_value_is_drift_at_its_line(self):
        report = profile_csv("n\n1\n2\nx\n3\n")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["value"], "x")
        self.assertEqual(drift[0]["expected"], "int")

    def test_drift_is_reported_per_column_with_index(self):
        report = profile_csv("a,b\n1,2020-01-01\nq,2020-01-02\n3,nope\n")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["column"], d["column_index"]) for d in drift],
                         [(3, "a", 1), (4, "b", 2)])

    def test_tie_prefers_int_over_string(self):
        report = profile_csv("n\n1\nx\n")
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 3)

    def test_drift_line_is_start_of_multiline_record(self):
        report = profile_csv('a,b\n1,2\n3,3\n"multi\nline",4\n5,5\n')
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["value"]) for d in drift], [(4, "multi\nline")])

    def test_blank_lines_are_skipped_but_keep_line_numbers(self):
        report = profile_csv("n\n1\n\n2\nx\n")
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 5)


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_report_exact_lines(self):
        report = profile_csv("a,b\n1,2\n3\n4,5,6\n7,8\n")
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 2, "actual": 1},
                {"line": 4, "expected": 2, "actual": 3},
            ],
        )

    def test_ragged_row_does_not_break_other_columns(self):
        report = profile_csv("a,b\n1,2\n3\n")
        self.assertEqual(_col(report, "a")["type"], "int")
        self.assertEqual(_col(report, "b")["null_count"], 1)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_names_listed_with_positions(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "columns": [1, 3]}],
        )

    def test_unique_headers_report_nothing(self):
        report = profile_csv("a,b\n1,2\n")
        self.assertEqual(report["anomalies"]["duplicate_headers"], [])

    def test_duplicate_columns_are_still_profiled_in_order(self):
        report = profile_csv("x,x\n1,a\n2,b\n")
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2])


class TestHighNull(unittest.TestCase):
    def test_column_above_threshold_is_flagged(self):
        report = profile_csv("a,b\n1,\n2,\n3,x\n")
        flagged = report["anomalies"]["high_null_columns"]
        self.assertEqual([f["name"] for f in flagged], ["b"])
        self.assertAlmostEqual(flagged[0]["null_rate"], 2 / 3)

    def test_threshold_is_strict_and_configurable(self):
        text = "a,b\n1,\n2,x\n"
        self.assertEqual(profile_csv(text)["anomalies"]["high_null_columns"], [])
        flagged = profile_csv(text, high_null_threshold=0.25)["anomalies"]["high_null_columns"]
        self.assertEqual([f["name"] for f in flagged], ["b"])

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestDialect(unittest.TestCase):
    def test_semicolon_detected(self):
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["column_count"], 2)

    def test_tab_detected(self):
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")

    def test_explicit_delimiter_overrides_detection(self):
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report["column_count"], 2)

    def test_single_column_defaults_to_comma(self):
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["delimiter"], ",")


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertIsNone(report["header_line"])
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_only_blank_lines(self):
        report = profile_csv("\n\n  \n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only_has_untyped_columns_and_zero_rates(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        col = _col(report, "a")
        self.assertIsNone(col["type"])
        self.assertEqual(col["null_rate"], 0.0)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_all_null_column_has_no_type(self):
        col = _col(profile_csv("a,b\n1,\n2,\n"), "b")
        self.assertIsNone(col["type"])
        self.assertEqual(col["null_rate"], 1.0)


class TestIsoDates(unittest.TestCase):
    def test_valid_iso_dates_typed_and_bounded(self):
        col = _col(profile_csv("d\n2024-02-29\n2023-12-31\n"), "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-12-31", "2024-02-29"))

    def test_impossible_calendar_date_is_string_drift(self):
        report = profile_csv("d\n2023-02-28\n2023-02-29\n2023-04-30\n")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["value"], d["found"]) for d in drift],
                         [(3, "2023-02-29", "string")])

    def test_other_date_formats_are_not_iso(self):
        report = profile_csv("d\n2024-01-01\n01/02/2024\n")
        self.assertEqual(report["anomalies"]["type_drift"][0]["value"], "01/02/2024")


class TestReportShape(unittest.TestCase):
    TEXT = "id,name,id,score,when\n1,a,2,1.5,2024-01-01\n2,,3,,\nx,c,4,2,2024-01-03\n5\n"

    def test_deterministic_and_json_serializable(self):
        first = json.dumps(profile_csv(self.TEXT), sort_keys=True)
        second = json.dumps(profile_csv(self.TEXT), sort_keys=True)
        self.assertEqual(first, second)

    def test_columns_follow_header_order(self):
        report = profile_csv(self.TEXT)
        self.assertEqual([c["name"] for c in report["columns"]],
                         ["id", "name", "id", "score", "when"])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_anomaly_lists_sorted_by_line_then_column(self):
        report = profile_csv(self.TEXT)
        drift = report["anomalies"]["type_drift"]
        keys = [(d["line"], d["column_index"]) for d in drift]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(keys, [(4, 1)])
        self.assertEqual([r["line"] for r in report["anomalies"]["ragged_rows"]], [5])

    def test_rejects_non_string_input(self):
        with self.assertRaises(TypeError):
            profile_csv(b"a\n1\n")


if __name__ == "__main__":
    unittest.main()
