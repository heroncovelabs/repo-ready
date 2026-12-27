import json
import unittest

from repo_ready.csv_profiler_d27o10c_089 import classify_cell, profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class TestClassifyCell(unittest.TestCase):
    def test_bool(self):
        self.assertEqual(classify_cell("True"), "bool")
        self.assertEqual(classify_cell(" false "), "bool")

    def test_int(self):
        self.assertEqual(classify_cell("-12"), "int")
        self.assertEqual(classify_cell("+7"), "int")

    def test_float(self):
        self.assertEqual(classify_cell("1.5"), "float")
        self.assertEqual(classify_cell("2e3"), "float")
        self.assertEqual(classify_cell(".5"), "float")

    def test_iso_date(self):
        self.assertEqual(classify_cell("2024-02-29"), "iso_date")

    def test_invalid_date_is_string(self):
        self.assertEqual(classify_cell("2023-02-29"), "string")
        self.assertEqual(classify_cell("2024-13-01"), "string")

    def test_nan_and_inf_are_strings(self):
        self.assertEqual(classify_cell("nan"), "string")
        self.assertEqual(classify_cell("inf"), "string")


class TestMixedTypes(unittest.TestCase):
    def test_int_column_with_float_counts_as_float(self):
        r = profile_csv("a\n1\n2.5\n3\n")
        c = _col(r, "a")
        self.assertEqual(c["type"], "float")
        self.assertEqual(r["type_drift"], [])
        self.assertEqual(c["min"], 1.0)
        self.assertEqual(c["max"], 3.0)

    def test_short_column_drift_is_reported_with_line(self):
        r = profile_csv("n\n1\n2\nx\n3\n")
        c = _col(r, "n")
        self.assertEqual(c["type"], "int")
        self.assertEqual(r["type_drift"], [
            {"line": 4, "column": "n", "value": "x", "expected_type": "int"},
        ])
        self.assertEqual(c["drift_count"], 1)
        self.assertEqual((c["min"], c["max"]), (1, 3))

    def test_majority_decides_not_minimum_share(self):
        r = profile_csv("v\nfoo\nbar\n1\n")
        c = _col(r, "v")
        self.assertEqual(c["type"], "string")
        self.assertEqual([d["line"] for d in r["type_drift"]], [4])

    def test_tie_goes_to_first_seen_type(self):
        r = profile_csv("v\nx\n1\n")
        self.assertEqual(_col(r, "v")["type"], "string")
        self.assertEqual(r["type_drift"][0]["line"], 3)

    def test_bool_and_date_columns(self):
        r = profile_csv("b,d\ntrue,2024-01-05\nFalse,2023-12-31\n,2024-03-01\n")
        b = _col(r, "b")
        d = _col(r, "d")
        self.assertEqual(b["type"], "bool")
        self.assertEqual((b["min"], b["max"]), (False, True))
        self.assertEqual(d["type"], "iso_date")
        self.assertEqual((d["min"], d["max"]), ("2023-12-31", "2024-03-01"))

    def test_string_bounds_and_distinct(self):
        r = profile_csv("s\nbeta\nalpha\nbeta\n")
        c = _col(r, "s")
        self.assertEqual((c["min"], c["max"]), ("alpha", "beta"))
        self.assertEqual(c["distinct_count"], 2)

    def test_null_rate_and_counts(self):
        r = profile_csv("a,b\n1,\n,  \n3,x\n4,y\n")
        a = _col(r, "a")
        b = _col(r, "b")
        self.assertEqual(a["null_count"], 1)
        self.assertEqual(a["null_rate"], 0.25)
        self.assertEqual(b["null_count"], 2)
        self.assertEqual(b["null_rate"], 0.5)
        self.assertEqual(a["distinct_count"], 3)
        self.assertEqual(a["max"], 4)

    def test_high_null_columns(self):
        r = profile_csv("a,b,c\n1,,\n2,,x\n3,,y\n", high_null_threshold=0.5)
        self.assertEqual(r["high_null_columns"], ["b"])
        self.assertTrue(_col(r, "b")["high_null"])
        self.assertFalse(_col(r, "c")["high_null"])

    def test_high_null_threshold_is_configurable(self):
        text = "a,b\n1,x\n,x\n,x\n"  # column a: null rate 2/3
        self.assertEqual(profile_csv(text, high_null_threshold=0.6)["high_null_columns"], ["a"])
        self.assertEqual(profile_csv(text, high_null_threshold=0.7)["high_null_columns"], [])

    def test_no_drift_when_all_cells_match(self):
        r = profile_csv("a,b\n1,x\n2,y\n")
        self.assertEqual(r["type_drift"], [])


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_reported_with_line_and_excluded(self):
        r = profile_csv("a,b\n1,2\n3\n4,5,6\n7,8\n")
        self.assertEqual(r["ragged_rows"], [
            {"line": 3, "expected": 2, "actual": 1},
            {"line": 4, "expected": 2, "actual": 3},
        ])
        self.assertEqual(r["row_count"], 4)
        self.assertEqual(r["well_formed_row_count"], 2)
        self.assertEqual(_col(r, "a")["row_count"], 2)

    def test_blank_lines_are_skipped_and_line_numbers_stay_physical(self):
        r = profile_csv("a\n\n1\n\nx\n")
        self.assertEqual(r["row_count"], 2)
        self.assertEqual(r["type_drift"][0]["line"], 5)

    def test_multiline_quoted_field_keeps_record_start_line(self):
        r = profile_csv('a,b\n"x\ny",1\nz,oops\n')
        self.assertEqual(r["ragged_rows"], [])
        self.assertEqual(r["columns"][0]["type"], "string")
        self.assertEqual(r["type_drift"], [
            {"line": 4, "column": "b", "value": "oops", "expected_type": "int"},
        ])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_headers_reported_with_indices(self):
        r = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(r["duplicate_headers"], [{"name": "id", "indices": [0, 2]}])
        self.assertEqual([c["name"] for c in r["columns"]], ["id", "name", "id"])

    def test_no_duplicates(self):
        self.assertEqual(profile_csv("a,b\n1,2\n")["duplicate_headers"], [])

    def test_header_names_are_stripped_before_duplicate_check(self):
        r = profile_csv("a, a \n1,2\n")
        self.assertEqual(r["duplicate_headers"], [{"name": "a", "indices": [0, 1]}])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        r = profile_csv("")
        self.assertEqual(r["header"], [])
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(r["type_drift"], [])

    def test_only_blank_lines(self):
        r = profile_csv("\n\n")
        self.assertEqual(r["columns"], [])

    def test_header_only(self):
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        c = _col(r, "a")
        self.assertEqual(c["null_rate"], 0.0)
        self.assertEqual(c["type"], "string")
        self.assertIsNone(c["min"])
        self.assertIsNone(c["max"])

    def test_all_null_column(self):
        r = profile_csv("a,b\n,1\n,2\n")
        c = _col(r, "a")
        self.assertEqual(c["null_rate"], 1.0)
        self.assertIsNone(c["min"])
        self.assertTrue(c["high_null"])

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="ab")
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)

    def test_malformed_csv_raises_value_error(self):
        with self.assertRaises(ValueError):
            profile_csv('a\n"x"y\n')


class TestIsoDates(unittest.TestCase):
    def test_iso_date_column_is_typed(self):
        r = profile_csv("d\n2024-01-01\n2024-06-15\n")
        c = _col(r, "d")
        self.assertEqual(c["type"], "iso_date")
        self.assertEqual(c["distinct_count"], 2)
        self.assertEqual((c["min"], c["max"]), ("2024-01-01", "2024-06-15"))

    def test_non_iso_date_is_drift(self):
        r = profile_csv("d\n2024-01-01\n01/02/2024\n2024-03-03\n")
        self.assertEqual(_col(r, "d")["type"], "iso_date")
        self.assertEqual(r["type_drift"], [
            {"line": 3, "column": "d", "value": "01/02/2024", "expected_type": "iso_date"},
        ])

    def test_impossible_date_is_string_drift(self):
        r = profile_csv("d\n2024-01-01\n2024-02-30\n2024-03-03\n")
        self.assertEqual(r["type_drift"][0]["line"], 3)


class TestDeterminism(unittest.TestCase):
    def test_report_is_json_serializable_and_repeatable(self):
        text = "b,a,c\n1,x,2024-01-01\n2.0,y,bad\n,z,2024-01-02\n"
        r1 = profile_csv(text)
        r2 = profile_csv(text)
        self.assertEqual(r1, r2)
        self.assertEqual(json.dumps(r1), json.dumps(r2))

    def test_columns_follow_header_order(self):
        r = profile_csv("z,m,a\n1,2,3\n")
        self.assertEqual([c["name"] for c in r["columns"]], ["z", "m", "a"])
        self.assertEqual([c["index"] for c in r["columns"]], [0, 1, 2])

    def test_drift_sorted_by_line_then_column(self):
        r = profile_csv("p,q\n1,1\nx,y\n2,z\n")
        # p is int (x on line 3 drifts); q is string (the 1 on line 2 drifts)
        self.assertEqual([(d["line"], d["column"]) for d in r["type_drift"]],
                         [(2, "q"), (3, "p")])


if __name__ == "__main__":
    unittest.main()
