import json
import unittest

from repo_ready.csv_profiler_d27o10c_213 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestInference(unittest.TestCase):
    def test_int_column_bounds_and_counts(self):
        r = profile_csv("a,b\n1,x\n2,\n3,x\n")
        a = _col(r, "a")
        self.assertEqual(a["type"], "int")
        self.assertEqual((a["min"], a["max"]), (1, 3))
        self.assertEqual(a["null_count"], 0)
        self.assertEqual(a["distinct_count"], 3)
        self.assertEqual(r["row_count"], 3)

    def test_null_rate_and_distinct_count(self):
        r = profile_csv('v\n1\n""\n1\n  \n')
        v = _col(r, "v")
        self.assertEqual(v["null_count"], 2)
        self.assertEqual(v["null_rate"], 0.5)
        self.assertEqual(v["distinct_count"], 1)

    def test_bool_column_has_no_bounds(self):
        r = profile_csv("f\nTrue\nfalse\nTRUE\n")
        f = _col(r, "f")
        self.assertEqual(f["type"], "bool")
        self.assertIsNone(f["min"])
        self.assertIsNone(f["max"])

    def test_string_column_bounds_are_lexicographic(self):
        r = profile_csv("s\nbanana\napple\ncherry\n")
        s = _col(r, "s")
        self.assertEqual(s["type"], "string")
        self.assertEqual((s["min"], s["max"]), ("apple", "cherry"))

    def test_mixed_int_and_float_is_float_without_drift(self):
        r = profile_csv("n\n1\n2.5\n3\n4.0\n")
        n = _col(r, "n")
        self.assertEqual(n["type"], "float")
        self.assertEqual((n["min"], n["max"]), (1.0, 4.0))
        self.assertEqual(r["anomalies"]["type_drift"], [])

    def test_dominant_int_flags_string_as_drift(self):
        r = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(_col(r, "n")["type"], "int")
        drift = r["anomalies"]["type_drift"]
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["value"], "x")

    def test_short_column_drift_reported(self):
        r = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(len(r["anomalies"]["type_drift"]), 1)
        r2 = profile_csv("n\n1\nx\n")
        self.assertEqual(r2["anomalies"]["type_drift"][0]["line"], 3)

    def test_majority_decides_type(self):
        r = profile_csv("n\nx\ny\n1\n")
        self.assertEqual(_col(r, "n")["type"], "string")
        self.assertEqual([d["line"] for d in r["anomalies"]["type_drift"]], [4])

    def test_non_finite_and_exotic_numbers_are_strings(self):
        r = profile_csv("n\n1\n2\n3\nnan\ninf\n1_000\n")
        self.assertEqual(_col(r, "n")["type"], "int")
        self.assertEqual(
            [d["line"] for d in r["anomalies"]["type_drift"]], [5, 6, 7]
        )


class TestIsoDates(unittest.TestCase):
    def test_iso_date_column(self):
        r = profile_csv("d\n2024-01-05\n2023-12-31\n")
        d = _col(r, "d")
        self.assertEqual(d["type"], "iso_date")
        self.assertEqual((d["min"], d["max"]), ("2023-12-31", "2024-01-05"))

    def test_invalid_calendar_date_is_string(self):
        r = profile_csv("d\n2024-01-05\n2024-02-30\n")
        self.assertEqual(_col(r, "d")["type"], "iso_date")
        drift = r["anomalies"]["type_drift"]
        self.assertEqual([(x["line"], x["value"]) for x in drift], [(3, "2024-02-30")])

    def test_date_drift_in_int_column(self):
        r = profile_csv("d\n1\n2\n2024-01-01\n")
        self.assertEqual(r["anomalies"]["type_drift"][0]["actual_type"], "iso_date")


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_report_exact_lines(self):
        r = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            r["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_missing_cells_count_as_null(self):
        r = profile_csv("a,b\n1,x\n2\n")
        self.assertEqual(_col(r, "b")["null_count"], 1)

    def test_blank_lines_are_ignored_but_counted_for_lines(self):
        r = profile_csv("a\n\n1\n\nx\n")
        self.assertEqual(r["row_count"], 2)
        self.assertEqual(r["anomalies"]["type_drift"][0]["line"], 5)

    def test_quoted_multiline_record_line_is_record_start(self):
        r = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual(r["anomalies"]["ragged_rows"][0]["line"], 4)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_positions(self):
        r = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            r["anomalies"]["duplicate_headers"],
            [{"name": "id", "positions": [1, 3]}],
        )

    def test_unique_headers_not_reported(self):
        r = profile_csv("a,b\n1,2\n")
        self.assertEqual(r["anomalies"]["duplicate_headers"], [])


class TestHighNull(unittest.TestCase):
    def test_high_null_column_reported(self):
        r = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(r["anomalies"]["high_null_columns"], ["b"])

    def test_threshold_is_strict(self):
        r = profile_csv("a,b\n1,\n2,x\n", null_threshold=0.5)
        self.assertEqual(r["anomalies"]["high_null_columns"], [])
        r = profile_csv("a,b\n1,\n2,x\n", null_threshold=0.4)
        self.assertEqual(r["anomalies"]["high_null_columns"], ["b"])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        r = profile_csv("")
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(r["column_count"], 0)
        self.assertEqual(r["anomalies"]["type_drift"], [])

    def test_only_blank_lines(self):
        r = profile_csv("\n\n\n")
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["row_count"], 0)

    def test_header_only(self):
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        a = _col(r, "a")
        self.assertEqual(a["null_rate"], 0.0)
        self.assertEqual(a["distinct_count"], 0)
        self.assertIsNone(a["min"])
        self.assertIsNone(a["max"])

    def test_all_null_column_is_string(self):
        r = profile_csv("a,b\n1,\n2,\n")
        self.assertEqual(_col(r, "b")["type"], "string")
        self.assertEqual(_col(r, "b")["null_rate"], 1.0)


class TestDialectAndDeterminism(unittest.TestCase):
    def test_sniffs_semicolon_and_tab(self):
        self.assertEqual(profile_csv("a;b;c\n1;2;3\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")

    def test_explicit_delimiter_overrides_sniffing(self):
        r = profile_csv("a;b\n1;2\n", delimiter=",")
        self.assertEqual(r["column_count"], 1)

    def test_columns_in_header_order(self):
        r = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in r["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in r["columns"]], [1, 2, 3])

    def test_report_is_json_serializable_and_repeatable(self):
        text = "a,b\n1,2024-01-01\nx,2024-01-02\n3\n"
        first = profile_csv(text)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(profile_csv(text), sort_keys=True))
        json.dumps(first)


if __name__ == "__main__":
    unittest.main()
