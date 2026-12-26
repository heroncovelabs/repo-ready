import json
import unittest

from repo_ready.csv_profiler_d26o7a_090 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_int_column(self):
        r = profile_csv("n\n1\n2\n3\n")
        self.assertEqual(_col(r, "n")["type"], "int")

    def test_float_column_absorbs_int_cells(self):
        r = profile_csv("x\n1\n2.5\n3\n")
        c = _col(r, "x")
        self.assertEqual(c["type"], "float")
        self.assertEqual(r["type_drift"], [])

    def test_bool_column(self):
        r = profile_csv("b\nTrue\nfalse\nTRUE\n")
        self.assertEqual(_col(r, "b")["type"], "bool")

    def test_iso_date_column(self):
        r = profile_csv("d\n2024-01-05\n2023-12-31\n")
        self.assertEqual(_col(r, "d")["type"], "iso_date")

    def test_string_column(self):
        r = profile_csv("s\nalpha\nbeta\n")
        self.assertEqual(_col(r, "s")["type"], "string")

    def test_invalid_calendar_date_is_string(self):
        r = profile_csv("d\n2024-01-01\n2024-02-30\n2024-01-02\n")
        c = _col(r, "d")
        self.assertEqual(c["type"], "iso_date")
        self.assertEqual([(e["line"], e["value"]) for e in r["type_drift"]],
                         [(3, "2024-02-30")])

    def test_nan_and_inf_are_strings(self):
        r = profile_csv("v\nnan\ninf\n1\n")
        self.assertEqual(_col(r, "v")["type"], "string")

    def test_null_rate_distinct_and_bounds(self):
        r = profile_csv("n,s\n1,a\n,a\n3,\n3,b\n")
        n = _col(r, "n")
        self.assertEqual(n["null_count"], 1)
        self.assertEqual(n["null_rate"], 0.25)
        self.assertEqual(n["distinct_count"], 2)
        self.assertEqual((n["min"], n["max"]), (1, 3))
        s = _col(r, "s")
        self.assertEqual(s["null_count"], 1)
        self.assertEqual(s["distinct_count"], 2)
        self.assertIsNone(s["min"])
        self.assertIsNone(s["max"])

    def test_float_bounds_include_int_cells(self):
        r = profile_csv("x\n1\n-2.5\n10\n")
        c = _col(r, "x")
        self.assertEqual((c["min"], c["max"]), (-2.5, 10.0))

    def test_date_bounds(self):
        r = profile_csv("d\n2024-03-01\n2023-12-31\n2024-01-15\n")
        c = _col(r, "d")
        self.assertEqual((c["min"], c["max"]), ("2023-12-31", "2024-03-01"))

    def test_explicit_delimiter(self):
        r = profile_csv("a;b\n1;2\n", delimiter=";")
        self.assertEqual(r["dialect"]["delimiter"], ";")
        self.assertEqual([c["name"] for c in r["columns"]], ["a", "b"])

    def test_sniffed_delimiter(self):
        r = profile_csv("a|b|c\n1|2|3\n4|5|6\n")
        self.assertEqual(r["dialect"]["delimiter"], "|")


class TestMixedTypes(unittest.TestCase):
    def test_short_column_drift_reported_with_line(self):
        r = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(_col(r, "n")["type"], "int")
        self.assertEqual(
            r["type_drift"],
            [{"line": 4, "column": "n", "value": "x",
              "expected": "int", "observed": "string"}],
        )

    def test_majority_wins_over_minority_type(self):
        r = profile_csv("n\nx\ny\n1\n")
        self.assertEqual(_col(r, "n")["type"], "string")
        self.assertEqual([e["line"] for e in r["type_drift"]], [4])

    def test_tie_resolves_to_string(self):
        r = profile_csv("n\n1\nx\n")
        self.assertEqual(_col(r, "n")["type"], "string")
        self.assertEqual([(e["line"], e["observed"]) for e in r["type_drift"]],
                         [(2, "int")])

    def test_int_counts_as_float_once_column_holds_float(self):
        r = profile_csv("n\n1\n2\n3\n4.5\n")
        self.assertEqual(_col(r, "n")["type"], "float")
        self.assertEqual(r["type_drift"], [])

    def test_float_column_with_string_is_drift(self):
        r = profile_csv("n\n1.5\n2\nabc\n3.5\n")
        self.assertEqual(_col(r, "n")["type"], "float")
        self.assertEqual([(e["line"], e["value"]) for e in r["type_drift"]],
                         [(4, "abc")])

    def test_drift_line_numbers_with_blank_line_and_quoted_newline(self):
        text = 'a,b\n1,"multi\nline"\n\n2,3\n4,5\nx,6\n'
        r = profile_csv(text, delimiter=",")
        self.assertEqual(r["row_count"], 4)
        self.assertEqual(r["type_drift"][0]["line"], 7)
        self.assertEqual(r["type_drift"][0]["column"], "a")


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_reported_with_line(self):
        r = profile_csv("a,b\n1,2\n3\n4,5,6\n")
        self.assertEqual(
            r["ragged_rows"],
            [
                {"line": 3, "expected": 2, "actual": 1},
                {"line": 4, "expected": 2, "actual": 3},
            ],
        )

    def test_ragged_rows_excluded_from_stats(self):
        r = profile_csv("a,b\n1,2\n3\n4,5,6\n")
        self.assertEqual(r["row_count"], 1)
        self.assertEqual(_col(r, "a")["null_count"], 0)

    def test_ragged_row_not_counted_as_drift(self):
        r = profile_csv("a\n1\n2\nxyz,q\n")
        self.assertEqual(r["type_drift"], [])
        self.assertEqual(r["ragged_rows"][0]["line"], 4)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_headers_reported(self):
        r = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            r["duplicate_headers"],
            [{"name": "id", "indices": [0, 2], "line": 1}],
        )

    def test_duplicate_columns_still_profiled_by_position(self):
        r = profile_csv("id,id\n1,x\n2,y\n")
        self.assertEqual([c["name"] for c in r["columns"]], ["id", "id"])
        self.assertEqual(r["columns"][0]["type"], "int")
        self.assertEqual(r["columns"][1]["type"], "string")

    def test_no_duplicates_yields_empty_list(self):
        r = profile_csv("a,b\n1,2\n")
        self.assertEqual(r["duplicate_headers"], [])


class TestHighNull(unittest.TestCase):
    def test_high_null_column_flagged(self):
        r = profile_csv("a,b\n1,\n2,\n3,5\n")
        self.assertEqual(r["high_null_columns"], ["b"])
        self.assertTrue(_col(r, "b")["high_null"])
        self.assertFalse(_col(r, "a")["high_null"])

    def test_threshold_is_inclusive(self):
        text = "a,b\n1,\n2,3\n"
        self.assertEqual(profile_csv(text)["high_null_columns"], ["b"])
        self.assertEqual(profile_csv(text, high_null_threshold=0.6)["high_null_columns"], [])

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        r = profile_csv("")
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(r["type_drift"], [])
        self.assertEqual(r["ragged_rows"], [])

    def test_header_only(self):
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual([c["name"] for c in r["columns"]], ["a", "b"])
        self.assertEqual(_col(r, "a")["null_rate"], 0.0)
        self.assertEqual(_col(r, "a")["type"], "string")

    def test_blank_lines_only(self):
        r = profile_csv("\n\n\n")
        self.assertEqual(r["columns"], [])

    def test_all_null_column(self):
        r = profile_csv("a,b\n,1\n,2\n")
        c = _col(r, "a")
        self.assertEqual(c["type"], "string")
        self.assertEqual(c["null_rate"], 1.0)
        self.assertTrue(c["high_null"])
        self.assertIsNone(c["min"])


class TestIsoDates(unittest.TestCase):
    def test_iso_date_recognised(self):
        r = profile_csv("d\n2024-02-29\n2023-01-01\n")
        self.assertEqual(_col(r, "d")["type"], "iso_date")
        self.assertEqual(r["type_drift"], [])

    def test_non_iso_date_format_is_drift(self):
        r = profile_csv("d\n2024-01-01\n2024-01-02\n01/02/2024\n")
        self.assertEqual(_col(r, "d")["type"], "iso_date")
        self.assertEqual(r["type_drift"][0]["line"], 4)
        self.assertEqual(r["type_drift"][0]["observed"], "string")

    def test_datetime_is_not_iso_date(self):
        r = profile_csv("d\n2024-01-01\n2024-01-02\n2024-01-03T10:00:00\n")
        self.assertEqual(_col(r, "d")["type"], "iso_date")
        self.assertEqual([(e["line"], e["value"]) for e in r["type_drift"]],
                         [(4, "2024-01-03T10:00:00")])


class TestReportShape(unittest.TestCase):
    def test_columns_in_header_order(self):
        r = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in r["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in r["columns"]], [0, 1, 2])

    def test_json_serialisable_and_deterministic(self):
        text = "id,when,flag,score\n1,2024-01-01,true,1.5\n2,,false,x\n3\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(json.dumps(first), json.dumps(second))
        self.assertEqual(first, second)

    def test_mixed_report_contents(self):
        text = "id,when,flag,score\n1,2024-01-01,true,1.5\n2,,false,x\n3\n"
        r = profile_csv(text)
        self.assertEqual(r["row_count"], 2)
        self.assertEqual(r["ragged_rows"], [{"line": 4, "expected": 4, "actual": 1}])
        self.assertEqual(_col(r, "flag")["type"], "bool")
        self.assertEqual(_col(r, "score")["type"], "string")
        self.assertEqual(_col(r, "score")["drift_count"], 1)
        self.assertEqual(_col(r, "when")["null_count"], 1)


if __name__ == "__main__":
    unittest.main()
