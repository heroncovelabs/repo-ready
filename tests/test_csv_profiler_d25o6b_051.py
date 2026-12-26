import json
import unittest

from repo_ready.csv_profiler_d25o6b_051 import detect_delimiter, profile_csv


def column(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class TestMixedTypes(unittest.TestCase):
    def test_int_column(self):
        r = profile_csv("n\n1\n2\n3\n")
        c = column(r, "n")
        self.assertEqual(c["type"], "int")
        self.assertEqual((c["min"], c["max"]), (1, 3))
        self.assertEqual(c["distinct_count"], 3)
        self.assertEqual(c["drift_count"], 0)

    def test_float_column_folds_int_cells(self):
        r = profile_csv("v\n1\n2.5\n3\n")
        c = column(r, "v")
        self.assertEqual(c["type"], "float")
        self.assertEqual((c["min"], c["max"]), (1.0, 3.0))
        self.assertEqual(r["anomalies"]["type_drift"], [])

    def test_bool_column(self):
        r = profile_csv("b\nTrue\nfalse\nTRUE\n")
        c = column(r, "b")
        self.assertEqual(c["type"], "bool")
        self.assertIsNone(c["min"])
        self.assertEqual(c["distinct_count"], 2)

    def test_string_column_bounds(self):
        r = profile_csv("s\nbanana\napple\ncherry\n")
        c = column(r, "s")
        self.assertEqual(c["type"], "string")
        self.assertEqual((c["min"], c["max"]), ("apple", "cherry"))

    def test_short_column_drift_reported_with_line(self):
        r = profile_csv("x\n1\n2\nx\n3\n")
        c = column(r, "x")
        self.assertEqual(c["type"], "int")
        self.assertEqual(c["drift_count"], 1)
        self.assertEqual(
            r["anomalies"]["type_drift"],
            [{"line": 4, "column": "x", "value": "x",
              "observed_type": "string", "expected_type": "int"}],
        )

    def test_majority_wins_without_minimum_share(self):
        r = profile_csv("a\n1\nx\nx\nx\n")
        c = column(r, "a")
        self.assertEqual(c["type"], "string")
        self.assertEqual([d["line"] for d in r["anomalies"]["type_drift"]], [2])

    def test_null_cells_are_not_drift(self):
        r = profile_csv("a,b\n1,\n,x\n2,  \n")
        self.assertEqual(column(r, "a")["null_count"], 1)
        self.assertEqual(column(r, "b")["null_count"], 2)
        self.assertEqual(r["anomalies"]["type_drift"], [])

    def test_drift_reports_each_column_and_line(self):
        r = profile_csv("a,b\n1,x\n2,y\nz,3\n")
        drift = [(d["line"], d["column"]) for d in r["anomalies"]["type_drift"]]
        self.assertEqual(drift, [(4, "a"), (4, "b")])


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_reported_with_line(self):
        r = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            r["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2},
             {"line": 4, "expected": 3, "actual": 4}],
        )
        self.assertEqual(r["row_count"], 3)
        self.assertEqual(r["well_formed_row_count"], 1)

    def test_ragged_rows_excluded_from_stats(self):
        r = profile_csv("a\n1\n2\nxyz,3\n")
        self.assertEqual(column(r, "a")["type"], "int")
        self.assertEqual(r["anomalies"]["type_drift"], [])

    def test_line_numbers_skip_blank_lines(self):
        r = profile_csv("a,b\n\n1\n")
        self.assertEqual(r["anomalies"]["ragged_rows"], [{"line": 3, "expected": 2, "actual": 1}])

    def test_quoted_multiline_record_line_is_start(self):
        r = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual(r["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_headers_reported(self):
        r = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            r["anomalies"]["duplicate_headers"],
            [{"name": "id", "line": 1, "columns": [0, 2]}],
        )

    def test_duplicate_columns_still_profiled_by_position(self):
        r = profile_csv("id,id\n1,x\n")
        self.assertEqual([c["index"] for c in r["columns"]], [0, 1])
        self.assertEqual(r["columns"][0]["type"], "int")
        self.assertEqual(r["columns"][1]["type"], "string")

    def test_unique_headers_no_anomaly(self):
        r = profile_csv("a,b\n1,2\n")
        self.assertEqual(r["anomalies"]["duplicate_headers"], [])


class TestHighNull(unittest.TestCase):
    def test_high_null_column_flagged(self):
        r = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(
            r["anomalies"]["high_null_columns"],
            [{"name": "b", "index": 1, "null_rate": 0.666667}],
        )

    def test_threshold_is_strict(self):
        r = profile_csv("a,b\n1,\n2,x\n")
        self.assertEqual(r["anomalies"]["high_null_columns"], [])


class TestIsoDates(unittest.TestCase):
    def test_iso_date_column(self):
        r = profile_csv("d\n2024-01-03\n2023-12-31\n")
        c = column(r, "d")
        self.assertEqual(c["type"], "iso_date")
        self.assertEqual((c["min"], c["max"]), ("2023-12-31", "2024-01-03"))

    def test_invalid_calendar_date_is_string(self):
        r = profile_csv("d\n2024-02-30\n2024-01-01\n")
        self.assertEqual(column(r, "d")["type"], "iso_date")
        self.assertEqual(
            [d["value"] for d in r["anomalies"]["type_drift"]], ["2024-02-30"]
        )

    def test_date_drift_in_int_column(self):
        r = profile_csv("d\n1\n2\n2024-01-01\n")
        self.assertEqual(column(r, "d")["type"], "int")
        self.assertEqual(r["anomalies"]["type_drift"][0]["observed_type"], "iso_date")


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        r = profile_csv("")
        self.assertEqual(r["header"], [])
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["row_count"], 0)

    def test_blank_lines_only(self):
        r = profile_csv("\n\n\n")
        self.assertEqual(r["columns"], [])

    def test_header_only(self):
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(column(r, "a")["null_rate"], 0.0)
        self.assertEqual(column(r, "a")["type"], "string")
        self.assertIsNone(column(r, "a")["min"])

    def test_all_null_column(self):
        r = profile_csv("a,b\n1,\n2,\n")
        self.assertEqual(column(r, "b")["null_rate"], 1.0)
        self.assertEqual(column(r, "b")["type"], "string")
        self.assertEqual(r["anomalies"]["high_null_columns"][0]["name"], "b")


class TestReportShape(unittest.TestCase):
    def test_json_serializable_and_deterministic(self):
        text = "z,a,m\n1,x,2024-01-01\n2,y,bad\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        self.assertEqual([c["name"] for c in first["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in first["columns"]], [0, 1, 2])

    def test_delimiter_override(self):
        r = profile_csv("a;b\n1;2\n", delimiter=";")
        self.assertEqual(r["header"], ["a", "b"])
        self.assertEqual(r["delimiter"], ";")

    def test_sniffed_semicolon_and_tab(self):
        self.assertEqual(detect_delimiter("a;b;c\n1;2;3\n4;5;6\n"), ";")
        self.assertEqual(detect_delimiter("a\tb\n1\t2\n"), "\t")
        self.assertEqual(detect_delimiter(""), ",")

    def test_bom_is_stripped(self):
        r = profile_csv("\ufeffa,b\n1,2\n")
        self.assertEqual(r["header"], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
