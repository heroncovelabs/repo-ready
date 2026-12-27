import json
import unittest

from repo_ready.csv_profiler_d27o10c_101 import profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class MixedTypeTests(unittest.TestCase):
    def test_infers_each_type(self):
        text = "a,b,c,d,e\n1,1.5,true,2024-01-02,hi\n2,2.5,false,2024-03-04,there\n"
        r = profile_csv(text)
        self.assertEqual(
            [c["type"] for c in r["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )

    def test_int_counts_as_float_once_column_holds_float(self):
        text = "v\n1\n2\n3.5\n4\n"
        r = profile_csv(text)
        self.assertEqual(_col(r, "v")["type"], "float")
        self.assertEqual(r["type_drift"], [])

    def test_most_common_type_decides_and_others_are_drift(self):
        text = "x\n1\n2\nx\n3\n"
        r = profile_csv(text)
        col = _col(r, "x")
        self.assertEqual(col["type"], "int")
        self.assertEqual(
            r["type_drift"],
            [{"line": 4, "column": "x", "index": 0, "value": "x",
              "expected": "int", "found": "string"}],
        )

    def test_drift_reported_in_short_column(self):
        r = profile_csv("c\n1\n2\nx\n3\n")
        self.assertEqual(_col(r, "c")["type"], "int")
        self.assertEqual([d["line"] for d in r["type_drift"]], [4])

    def test_tie_goes_to_more_general_type(self):
        r = profile_csv("c\n1\nx\n")
        self.assertEqual(_col(r, "c")["type"], "string")
        self.assertEqual([d["line"] for d in r["type_drift"]], [2])

    def test_null_rate_distinct_and_bounds(self):
        text = "n,s\n3,b\n,a\n1,b\n 7 ,\n"
        r = profile_csv(text)
        n = _col(r, "n")
        self.assertEqual(n["type"], "int")
        self.assertEqual(n["null_count"], 1)
        self.assertEqual(n["null_rate"], 0.25)
        self.assertEqual(n["distinct_count"], 3)
        self.assertEqual((n["min"], n["max"]), (1, 7))
        s = _col(r, "s")
        self.assertEqual(s["null_count"], 1)
        self.assertEqual(s["distinct_count"], 2)
        self.assertEqual((s["min"], s["max"]), ("a", "b"))

    def test_float_bounds_are_floats(self):
        r = profile_csv("v\n1\n-2.5\n")
        v = _col(r, "v")
        self.assertEqual((v["min"], v["max"]), (-2.5, 1.0))

    def test_bool_has_no_bounds(self):
        r = profile_csv("b\ntrue\nFALSE\n")
        b = _col(r, "b")
        self.assertEqual(b["type"], "bool")
        self.assertIsNone(b["min"])
        self.assertIsNone(b["max"])

    def test_nan_and_inf_are_strings(self):
        r = profile_csv("v\nnan\ninf\n")
        self.assertEqual(_col(r, "v")["type"], "string")


class RaggedRowTests(unittest.TestCase):
    def test_short_and_long_rows_reported_with_line_numbers(self):
        text = "a,b\n1,2\n3\n4,5,6\n7,8\n"
        r = profile_csv(text)
        self.assertEqual(
            r["ragged_rows"],
            [{"line": 3, "expected": 2, "found": 1},
             {"line": 4, "expected": 2, "found": 3}],
        )
        self.assertEqual(r["row_count"], 4)
        self.assertEqual(r["profiled_row_count"], 2)
        self.assertEqual(_col(r, "a")["null_count"], 0)

    def test_line_number_counts_quoted_multiline_records(self):
        text = 'a,b\n"x\ny",1\n2\n'
        r = profile_csv(text)
        self.assertEqual(r["ragged_rows"], [{"line": 4, "expected": 2, "found": 1}])

    def test_blank_lines_are_skipped_but_counted_for_line_numbers(self):
        text = "a,b\n\n1\n"
        r = profile_csv(text)
        self.assertEqual(r["ragged_rows"], [{"line": 3, "expected": 2, "found": 1}])


class DuplicateHeaderTests(unittest.TestCase):
    def test_duplicate_names_reported(self):
        r = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            r["duplicate_headers"],
            [{"name": "id", "line": 1, "indexes": [0, 2]}],
        )

    def test_duplicate_columns_still_profiled_in_order(self):
        r = profile_csv("id,name,id\n1,a,2\n3,b,4\n")
        self.assertEqual([c["index"] for c in r["columns"]], [0, 1, 2])
        self.assertEqual([c["name"] for c in r["columns"]], ["id", "name", "id"])

    def test_no_duplicates_reports_empty(self):
        self.assertEqual(profile_csv("a,b\n1,2\n")["duplicate_headers"], [])


class HighNullTests(unittest.TestCase):
    def test_high_null_column_flagged_at_threshold(self):
        r = profile_csv("a,b\n1,\n2,\n3,x\n4,\n")
        self.assertEqual(r["high_null_columns"], ["b"])
        self.assertEqual(_col(r, "b")["null_rate"], 0.75)

    def test_custom_threshold(self):
        r = profile_csv("a,b\n1,\n2,x\n", null_threshold=0.5)
        self.assertEqual(r["high_null_columns"], ["b"])
        r = profile_csv("a,b\n1,\n2,x\n", null_threshold=0.6)
        self.assertEqual(r["high_null_columns"], [])


class ISODateTests(unittest.TestCase):
    def test_valid_dates_are_iso_date(self):
        r = profile_csv("d\n2024-02-29\n1999-12-31\n")
        d = _col(r, "d")
        self.assertEqual(d["type"], "iso_date")
        self.assertEqual((d["min"], d["max"]), ("1999-12-31", "2024-02-29"))

    def test_impossible_date_is_string(self):
        r = profile_csv("d\n2023-02-29\n2024-01-01\n2024-01-02\n")
        self.assertEqual(_col(r, "d")["type"], "iso_date")
        self.assertEqual([d["value"] for d in r["type_drift"]], ["2023-02-29"])

    def test_slash_dates_are_not_iso(self):
        r = profile_csv("d\n01/02/2024\n")
        self.assertEqual(_col(r, "d")["type"], "string")


class EmptyInputTests(unittest.TestCase):
    def test_empty_text(self):
        r = profile_csv("")
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["row_count"], 0)
        self.assertIsNone(r["header_line"])
        json.dumps(r)

    def test_only_blank_lines(self):
        r = profile_csv("\n\n")
        self.assertEqual(r["columns"], [])

    def test_header_only(self):
        r = profile_csv("a,b\n")
        self.assertEqual([c["name"] for c in r["columns"]], ["a", "b"])
        self.assertEqual(_col(r, "a")["null_rate"], 0.0)
        self.assertEqual(_col(r, "a")["type"], "string")
        self.assertIsNone(_col(r, "a")["min"])
        self.assertEqual(r["high_null_columns"], [])

    def test_all_null_column(self):
        r = profile_csv("a,b\n1,\n2,\n")
        b = _col(r, "b")
        self.assertEqual(b["null_rate"], 1.0)
        self.assertEqual(b["distinct_count"], 0)
        self.assertEqual(r["high_null_columns"], ["b"])


class DeterminismTests(unittest.TestCase):
    def test_report_is_json_serializable_and_stable(self):
        text = "z,a,m\n1,x,2024-01-01\n2,y\n3,x,2024-01-02\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(
            json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True)
        )
        self.assertEqual([c["name"] for c in first["columns"]], ["z", "a", "m"])

    def test_invalid_options_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="::")
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
