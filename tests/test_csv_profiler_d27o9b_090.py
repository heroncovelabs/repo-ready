import json
import unittest

from repo_ready.csv_profiler_d27o9b_090 import profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class TestTypeInference(unittest.TestCase):
    def test_int_column(self):
        r = profile_csv("n\n1\n2\n3\n")
        c = _col(r, "n")
        self.assertEqual(c["inferred_type"], "int")
        self.assertEqual((c["min"], c["max"]), (1, 3))

    def test_float_column_and_int_promotion(self):
        r = profile_csv("v\n1\n2.5\n3\n")
        c = _col(r, "v")
        self.assertEqual(c["inferred_type"], "float")
        self.assertEqual((c["min"], c["max"]), (1.0, 3.0))
        self.assertEqual(r["issues"]["type_drift"], [])

    def test_bool_column(self):
        r = profile_csv("b\nTrue\nfalse\nTRUE\n")
        self.assertEqual(_col(r, "b")["inferred_type"], "bool")
        self.assertIsNone(_col(r, "b")["min"])

    def test_string_column_bounds_are_lexicographic(self):
        r = profile_csv("s\nbanana\napple\ncherry\n")
        c = _col(r, "s")
        self.assertEqual(c["inferred_type"], "string")
        self.assertEqual((c["min"], c["max"]), ("apple", "cherry"))

    def test_mixed_types_dominant_wins_and_others_are_drift(self):
        r = profile_csv("a\n1\n2\nx\n3\n")
        c = _col(r, "a")
        self.assertEqual(c["inferred_type"], "int")
        self.assertEqual((c["min"], c["max"]), (1, 3))
        drift = r["issues"]["type_drift"]
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["value"], "x")
        self.assertEqual(drift[0]["expected_type"], "int")
        self.assertEqual(drift[0]["actual_type"], "string")

    def test_short_column_drift_is_reported(self):
        r = profile_csv("a\n1\n2\nx\n3")
        self.assertEqual([d["line"] for d in r["issues"]["type_drift"]], [4])

    def test_drift_in_float_column_is_reported_with_line(self):
        r = profile_csv("v\n1.5\n2\nabc\n")
        self.assertEqual(_col(r, "v")["inferred_type"], "float")
        drift = r["issues"]["type_drift"]
        self.assertEqual([(d["line"], d["value"]) for d in drift], [(4, "abc")])

    def test_null_rate_distinct_count_and_nulls_not_drift(self):
        r = profile_csv("a,b\n1,x\n,x\n2,\n,y\n")
        a = _col(r, "a")
        self.assertEqual(a["null_count"], 2)
        self.assertEqual(a["non_null_count"], 2)
        self.assertEqual(a["null_rate"], 0.5)
        self.assertEqual(a["distinct_count"], 2)
        b = _col(r, "b")
        self.assertEqual(b["null_count"], 1)
        self.assertEqual(b["distinct_count"], 2)
        self.assertEqual(r["issues"]["type_drift"], [])

    def test_all_null_column_has_no_type(self):
        r = profile_csv("a,b\n1,\n2,  \n")
        b = _col(r, "b")
        self.assertIsNone(b["inferred_type"])
        self.assertEqual(b["null_rate"], 1.0)
        self.assertIsNone(b["min"])


class TestIsoDates(unittest.TestCase):
    def test_iso_date_column(self):
        r = profile_csv("d\n2024-01-05\n2023-12-31\n2024-02-29\n")
        c = _col(r, "d")
        self.assertEqual(c["inferred_type"], "iso_date")
        self.assertEqual((c["min"], c["max"]), ("2023-12-31", "2024-02-29"))

    def test_invalid_calendar_date_is_string(self):
        r = profile_csv("d\n2024-02-30\n2024-01-01\n2024-01-02\n")
        c = _col(r, "d")
        self.assertEqual(c["inferred_type"], "iso_date")
        self.assertEqual([d["value"] for d in r["issues"]["type_drift"]], ["2024-02-30"])

    def test_non_iso_date_format_is_drift(self):
        r = profile_csv("d\n2024-01-01\n01/02/2024\n2024-01-03\n")
        drift = r["issues"]["type_drift"]
        self.assertEqual([(d["line"], d["actual_type"]) for d in drift], [(3, "string")])


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_lines(self):
        r = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            r["issues"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_missing_cells_count_as_nulls(self):
        r = profile_csv("a,b\n1,x\n2\n")
        self.assertEqual(_col(r, "b")["null_count"], 1)

    def test_blank_lines_are_skipped_but_counted_for_line_numbers(self):
        r = profile_csv("a,b\n1,2\n\n3\n")
        self.assertEqual(r["row_count"], 2)
        self.assertEqual(r["issues"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])

    def test_line_number_of_multiline_quoted_record(self):
        r = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual(r["issues"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reported_with_indexes(self):
        r = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            r["issues"]["duplicate_headers"],
            [{"name": "id", "indexes": [0, 2]}],
        )
        self.assertEqual(r["column_count"], 3)
        self.assertEqual([c["name"] for c in r["columns"]], ["id", "name", "id"])

    def test_unique_headers_report_nothing(self):
        r = profile_csv("a,b\n1,2\n")
        self.assertEqual(r["issues"]["duplicate_headers"], [])


class TestHighNull(unittest.TestCase):
    def test_high_null_column_flagged_at_threshold(self):
        r = profile_csv("a,b\n1,\n2,\n3,z\n4,\n", null_threshold=0.5)
        names = [h["name"] for h in r["issues"]["high_null_columns"]]
        self.assertEqual(names, ["b"])
        self.assertEqual(r["issues"]["high_null_columns"][0]["null_rate"], 0.75)

    def test_low_null_column_not_flagged(self):
        r = profile_csv("a\n1\n\n2\n3\n")
        self.assertEqual(r["issues"]["high_null_columns"], [])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_string(self):
        r = profile_csv("")
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(r["column_count"], 0)
        self.assertEqual(r["issues"]["type_drift"], [])

    def test_only_blank_lines(self):
        r = profile_csv("\n\n\n")
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["row_count"], 0)

    def test_header_only_has_zero_null_rate_and_no_type(self):
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        c = _col(r, "a")
        self.assertIsNone(c["inferred_type"])
        self.assertEqual(c["null_rate"], 0.0)
        self.assertEqual(r["issues"]["high_null_columns"], [])


class TestDialectAndDeterminism(unittest.TestCase):
    def test_semicolon_delimiter_detected(self):
        r = profile_csv("a;b\n1;2\n")
        self.assertEqual(r["dialect"]["delimiter"], ";")
        self.assertEqual(_col(r, "b")["inferred_type"], "int")

    def test_explicit_delimiter_override(self):
        r = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(r["dialect"]["delimiter"], "|")

    def test_invalid_null_threshold_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)

    def test_report_is_json_serializable_and_deterministic(self):
        text = "z,a,m\n2024-01-01,1.5,x\n,2,y\nbad\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        self.assertEqual([c["name"] for c in first["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in first["columns"]], [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
