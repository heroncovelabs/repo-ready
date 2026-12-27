import json
import unittest

from repo_ready.csv_profiler_d27o10c_065 import profile_csv


def col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class MixedTypesTests(unittest.TestCase):
    def test_infers_each_type(self):
        text = "i,f,b,d,s\n1,1.5,true,2024-01-02,abc\n2,2.5,False,2024-02-03,def\n"
        r = profile_csv(text)
        self.assertEqual(col(r, "i")["type"], "int")
        self.assertEqual(col(r, "f")["type"], "float")
        self.assertEqual(col(r, "b")["type"], "bool")
        self.assertEqual(col(r, "d")["type"], "iso_date")
        self.assertEqual(col(r, "s")["type"], "string")
        self.assertEqual(r["type_drift"], [])

    def test_int_counts_as_float_once_column_holds_float(self):
        r = profile_csv("v\n1\n2\n2.5\n")
        self.assertEqual(col(r, "v")["type"], "float")
        self.assertEqual(r["type_drift"], [])
        self.assertEqual(col(r, "v")["max"], 2.5)

    def test_pure_int_column_stays_int(self):
        r = profile_csv("v\n1\n2\n3\n")
        self.assertEqual(col(r, "v")["type"], "int")
        self.assertEqual(col(r, "v")["min"], 1)
        self.assertEqual(col(r, "v")["max"], 3)

    def test_drift_reported_in_short_column_with_line(self):
        r = profile_csv("c\n1\n2\nx\n3\n")
        self.assertEqual(col(r, "c")["type"], "int")
        self.assertEqual(r["type_drift"], [
            {"line": 4, "column": 0, "name": "c", "value": "x", "expected_type": "int"}
        ])

    def test_spec_example_one_two_x_three(self):
        r = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(col(r, "n")["type"], "int")
        self.assertEqual([(d["line"], d["value"]) for d in r["type_drift"]], [(4, "x")])

    def test_drift_after_float_column_is_string_cell(self):
        r = profile_csv("c\n1.5\nx\n2\n")
        self.assertEqual(col(r, "c")["type"], "float")
        self.assertEqual([d["line"] for d in r["type_drift"]], [3])

    def test_null_rate_distinct_and_bounds(self):
        r = profile_csv("a,b\n1,x\n,x\n3,\n3,y\n")
        a = col(r, "a")
        self.assertEqual(a["null_count"], 1)
        self.assertEqual(a["null_rate"], 0.25)
        self.assertEqual(a["distinct_count"], 2)
        self.assertEqual((a["min"], a["max"]), (1, 3))
        b = col(r, "b")
        self.assertEqual(b["null_count"], 1)
        self.assertEqual(b["distinct_count"], 2)

    def test_tie_broken_by_first_appearance(self):
        r = profile_csv("c\nabc\n1\n")
        self.assertEqual(col(r, "c")["type"], "string")
        self.assertEqual([d["line"] for d in r["type_drift"]], [3])

    def test_iso_date_bounds_and_invalid_date(self):
        r = profile_csv("d\n2024-03-01\n2023-12-31\n2024-02-30\n")
        d = col(r, "d")
        self.assertEqual(d["type"], "iso_date")
        self.assertEqual((d["min"], d["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual([x["line"] for x in r["type_drift"]], [4])

    def test_iso_date_column_drift(self):
        r = profile_csv("d\n2024-01-01\nnot-a-date\n2024-01-03\n")
        self.assertEqual(col(r, "d")["type"], "iso_date")
        self.assertEqual(r["type_drift"][0]["line"], 3)


class RaggedRowTests(unittest.TestCase):
    def test_short_row_reported_with_line(self):
        r = profile_csv("a,b,c\n1,2,3\n4,5\n")
        self.assertEqual(r["ragged_rows"], [{"line": 3, "expected": 3, "actual": 2}])

    def test_long_row_reported_with_line(self):
        r = profile_csv("a,b\n1,2\n\n3,4,5\n")
        self.assertEqual(r["ragged_rows"], [{"line": 4, "expected": 2, "actual": 3}])

    def test_missing_cells_count_as_null(self):
        r = profile_csv("a,b\n1,x\n2\n")
        self.assertEqual(col(r, "b")["null_count"], 1)
        self.assertEqual(r["ragged_rows"][0]["line"], 3)

    def test_line_numbers_with_multiline_quoted_field(self):
        r = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual(r["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])


class DuplicateHeaderTests(unittest.TestCase):
    def test_duplicate_headers_reported(self):
        r = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(r["duplicate_headers"], [
            {"name": "id", "columns": [0, 2], "line": 1}
        ])
        self.assertEqual([c["name"] for c in r["columns"]], ["id", "name", "id"])

    def test_no_duplicates_no_issue(self):
        self.assertEqual(profile_csv("a,b\n1,2\n")["duplicate_headers"], [])


class HighNullTests(unittest.TestCase):
    def test_high_null_column_flagged(self):
        r = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual([h["name"] for h in r["high_null_columns"]], ["b"])
        self.assertEqual(r["high_null_columns"][0]["null_rate"], 0.666667)

    def test_threshold_is_configurable(self):
        r = profile_csv("a,b\n1,\n2,\n3,x\n", high_null_threshold=0.9)
        self.assertEqual(r["high_null_columns"], [])


class EmptyInputTests(unittest.TestCase):
    def test_empty_text(self):
        r = profile_csv("")
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(r["header"], [])

    def test_blank_lines_only(self):
        self.assertEqual(profile_csv("\n\n  \n")["row_count"], 0)

    def test_header_only(self):
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(col(r, "a")["null_rate"], 0.0)
        self.assertEqual(col(r, "a")["type"], "string")
        self.assertEqual(r["high_null_columns"], [])

    def test_all_null_column(self):
        r = profile_csv("a,b\n1,\n2,\n")
        self.assertEqual(col(r, "b")["null_rate"], 1.0)
        self.assertEqual(col(r, "b")["min"], None)


class DeterminismAndDialectTests(unittest.TestCase):
    TEXT = "a;b\n1;x\n2;y\nz;w\n"

    def test_sniffs_semicolon(self):
        r = profile_csv(self.TEXT)
        self.assertEqual(r["delimiter"], ";")
        self.assertEqual(len(r["type_drift"]), 1)

    def test_explicit_delimiter(self):
        r = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(r["header"], ["a", "b"])

    def test_json_serializable_and_repeatable(self):
        a = json.dumps(profile_csv(self.TEXT), sort_keys=True)
        b = json.dumps(profile_csv(self.TEXT), sort_keys=True)
        self.assertEqual(a, b)

    def test_columns_in_header_order(self):
        r = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in r["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in r["columns"]], [0, 1, 2])

    def test_rejects_bad_arguments(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="ab")
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=2)


if __name__ == "__main__":
    unittest.main()
