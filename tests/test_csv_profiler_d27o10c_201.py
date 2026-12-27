import json
import unittest

from repo_ready.csv_profiler_d27o10c_201 import profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class TestTypeInference(unittest.TestCase):
    def test_mixed_types_are_inferred_per_column(self):
        text = (
            "i,f,b,d,s\n"
            "1,1.5,true,2024-01-02,apple\n"
            "2,2.5,false,2024-03-04,banana\n"
            "3,3,TRUE,2023-12-31,cherry\n"
        )
        r = profile_csv(text)
        self.assertEqual(_col(r, "i")["type"], "int")
        self.assertEqual(_col(r, "f")["type"], "float")
        self.assertEqual(_col(r, "b")["type"], "bool")
        self.assertEqual(_col(r, "d")["type"], "iso_date")
        self.assertEqual(_col(r, "s")["type"], "string")
        self.assertEqual(r["ragged_rows"], [])
        self.assertEqual(r["type_drift"], [])

    def test_int_counts_as_float_once_column_holds_float(self):
        text = "x\n1\n2\n3.5\n"
        r = profile_csv(text)
        col = _col(r, "x")
        self.assertEqual(col["type"], "float")
        self.assertEqual(col["drift_lines"], [])
        self.assertEqual(r["type_drift"], [])
        self.assertEqual(col["min"], 1.0)
        self.assertEqual(col["max"], 3.5)

    def test_plain_int_column_bounds_are_ints(self):
        r = profile_csv("n\n5\n-2\n10\n")
        col = _col(r, "n")
        self.assertEqual(col["type"], "int")
        self.assertEqual((col["min"], col["max"]), (-2, 10))

    def test_null_rate_distinct_and_bounds(self):
        text = "a,b\n1,x\n,x\n2,\n  ,y\n"
        r = profile_csv(text)
        a = _col(r, "a")
        self.assertEqual(a["null_count"], 2)
        self.assertEqual(a["non_null_count"], 2)
        self.assertEqual(a["null_rate"], 0.5)
        self.assertEqual(a["distinct_count"], 2)
        self.assertEqual((a["min"], a["max"]), (1, 2))
        b = _col(r, "b")
        self.assertEqual(b["null_count"], 1)
        self.assertEqual(b["distinct_count"], 2)
        self.assertEqual((b["min"], b["max"]), ("x", "y"))

    def test_string_bounds_are_lexicographic(self):
        r = profile_csv("s\nbanana\napple\ncherry\n")
        col = _col(r, "s")
        self.assertEqual((col["min"], col["max"]), ("apple", "cherry"))

    def test_bool_column_has_no_bounds(self):
        r = profile_csv("b\ntrue\nfalse\n")
        col = _col(r, "b")
        self.assertEqual(col["type"], "bool")
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])

    def test_most_common_type_decides_and_ties_follow_priority(self):
        # 3 ints vs 1 string: int wins, the string is drift.
        r = profile_csv("v\n1\n2\nx\n3\n")
        col = _col(r, "v")
        self.assertEqual(col["type"], "int")
        self.assertEqual(col["drift_lines"], [4])
        # 1 int vs 1 string tie: int has priority over string.
        r = profile_csv("v\n1\nx\n")
        self.assertEqual(_col(r, "v")["type"], "int")
        # 1 bool vs 1 iso_date tie: bool has priority over iso_date.
        r = profile_csv("v\ntrue\n2024-01-01\n")
        self.assertEqual(_col(r, "v")["type"], "bool")

    def test_mostly_strings_make_numbers_drift(self):
        r = profile_csv("v\nfoo\nbar\n7\n")
        self.assertEqual(_col(r, "v")["type"], "string")
        self.assertEqual(
            r["type_drift"],
            [{"line": 4, "column": "v", "value": "7",
              "detected": "int", "expected": "string"}],
        )


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_report_exact_lines(self):
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        r = profile_csv(text)
        self.assertEqual(
            r["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )
        # Missing cell in the short row counts as null.
        self.assertEqual(_col(r, "c")["null_count"], 1)

    def test_ragged_line_numbers_account_for_multiline_quotes_and_blanks(self):
        text = 'a,b\n"multi\nline",1\n\n3\n'
        r = profile_csv(text)
        self.assertEqual(r["ragged_rows"], [{"line": 5, "expected": 2, "actual": 1}])
        self.assertEqual(r["row_count"], 2)

    def test_duplicate_headers_are_reported(self):
        r = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(r["duplicate_headers"], [{"name": "id", "count": 2}])
        self.assertEqual([c["name"] for c in r["columns"]], ["id", "name", "id"])

    def test_no_duplicate_headers_when_unique(self):
        r = profile_csv("a,b\n1,2\n")
        self.assertEqual(r["duplicate_headers"], [])

    def test_high_null_columns_use_threshold(self):
        text = "a,b,c\n1,,\n2,,x\n3,,\n4,,y\n"
        r = profile_csv(text)
        self.assertEqual(r["high_null_columns"], ["b", "c"])
        r = profile_csv(text, high_null_threshold=0.9)
        self.assertEqual(r["high_null_columns"], ["b"])

    def test_type_drift_reports_exact_lines_in_short_column(self):
        r = profile_csv("col\n1\n2\nx\n3\n")
        self.assertEqual(_col(r, "col")["drift_lines"], [4])
        self.assertEqual(r["type_drift"][0]["line"], 4)
        self.assertEqual(r["type_drift"][0]["value"], "x")

    def test_drift_line_after_blank_line_is_exact(self):
        r = profile_csv("col\n1\n\n2\nx\n")
        self.assertEqual(_col(r, "col")["drift_lines"], [5])


class TestReportShape(unittest.TestCase):
    def test_report_is_json_serializable_and_deterministic(self):
        text = "b,a\n2024-01-01,1\n,2.5\nbad,x\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True),
                         json.dumps(second, sort_keys=True))
        json.dumps(first)

    def test_columns_follow_header_order(self):
        r = profile_csv("zeta,alpha,mid\n1,2,3\n")
        self.assertEqual([c["name"] for c in r["columns"]], ["zeta", "alpha", "mid"])
        self.assertEqual([c["index"] for c in r["columns"]], [0, 1, 2])

    def test_delimiter_is_sniffed_or_given(self):
        r = profile_csv("a;b\n1;2\n")
        self.assertEqual(r["dialect"]["delimiter"], ";")
        self.assertEqual(r["header"], ["a", "b"])
        r = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(r["dialect"]["delimiter"], "|")
        self.assertEqual(_col(r, "b")["type"], "int")


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self):
        r = profile_csv("")
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(r["ragged_rows"], [])
        self.assertEqual(r["type_drift"], [])
        json.dumps(r)

    def test_blank_lines_only(self):
        r = profile_csv("\n\n")
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["row_count"], 0)

    def test_header_only_has_zero_rows_and_zero_null_rate(self):
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(len(r["columns"]), 2)
        for c in r["columns"]:
            self.assertEqual(c["null_rate"], 0.0)
            self.assertEqual(c["type"], "string")
            self.assertIsNone(c["min"])
        self.assertEqual(r["high_null_columns"], [])

    def test_all_null_column_is_not_high_null_without_rows(self):
        r = profile_csv("a\n")
        self.assertEqual(r["high_null_columns"], [])

    def test_iso_dates_are_validated(self):
        r = profile_csv("d\n2024-02-29\n2023-02-29\n2024-13-01\n")
        col = _col(r, "d")
        # 2023-02-29 and 2024-13-01 are not valid dates; they are strings.
        self.assertEqual(col["type"], "string")
        r = profile_csv("d\n2024-02-29\n2024-01-15\n")
        col = _col(r, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2024-01-15", "2024-02-29"))

    def test_iso_date_drift_against_int_column(self):
        r = profile_csv("d\n2024-01-01\n2024-01-02\n5\n")
        self.assertEqual(_col(r, "d")["type"], "iso_date")
        self.assertEqual(r["type_drift"][0]["line"], 4)
        self.assertEqual(r["type_drift"][0]["detected"], "int")


if __name__ == "__main__":
    unittest.main()
