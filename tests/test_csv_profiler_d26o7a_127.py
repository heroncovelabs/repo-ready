import json
import unittest

from repo_ready.csv_profiler_d26o7a_127 import profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class TestInferredTypes(unittest.TestCase):
    def test_int_column(self):
        r = profile_csv("n\n1\n-2\n+3\n")
        c = _col(r, "n")
        self.assertEqual(c["inferred_type"], "int")
        self.assertEqual((c["min"], c["max"]), (-2, 3))

    def test_int_promotes_to_float_when_float_present(self):
        r = profile_csv("x\n1\n2.5\n3\n")
        c = _col(r, "x")
        self.assertEqual(c["inferred_type"], "float")
        self.assertEqual(r["type_drift"], [])
        self.assertEqual((c["min"], c["max"]), (1.0, 3.0))

    def test_bool_column(self):
        r = profile_csv("flag\nTrue\nfalse\nTRUE\n")
        c = _col(r, "flag")
        self.assertEqual(c["inferred_type"], "bool")
        self.assertIsNone(c["min"])
        self.assertIsNone(c["max"])

    def test_string_column_bounds_are_lexicographic(self):
        r = profile_csv("s\nbanana\napple\ncherry\n")
        c = _col(r, "s")
        self.assertEqual(c["inferred_type"], "string")
        self.assertEqual((c["min"], c["max"]), ("apple", "cherry"))

    def test_mixed_types_most_common_wins_others_are_drift(self):
        r = profile_csv("m\n1\n2\nx\n3\ntrue\n")
        self.assertEqual(_col(r, "m")["inferred_type"], "int")
        drift = [(d["line"], d["value"], d["actual_type"]) for d in r["type_drift"]]
        self.assertEqual(drift, [(4, "x", "string"), (6, "true", "bool")])

    def test_short_column_drift_is_reported(self):
        r = profile_csv("v\n1\n2\nx\n3\n")
        self.assertEqual(_col(r, "v")["inferred_type"], "int")
        self.assertEqual(len(r["type_drift"]), 1)
        d = r["type_drift"][0]
        self.assertEqual((d["line"], d["value"]), (4, "x"))
        self.assertEqual((d["expected_type"], d["actual_type"]), ("int", "string"))

    def test_tie_goes_to_more_general_type(self):
        r = profile_csv("t\n1\nx\n")
        self.assertEqual(_col(r, "t")["inferred_type"], "string")
        self.assertEqual([d["line"] for d in r["type_drift"]], [2])

    def test_null_rate_distinct_count(self):
        r = profile_csv("a,b\n1,\n1,  \n2,3\n\n")
        b = _col(r, "b")
        self.assertEqual(b["null_count"], 2)
        self.assertEqual(b["null_rate"], 0.666667)
        self.assertEqual(b["distinct_count"], 1)
        self.assertEqual(_col(r, "a")["distinct_count"], 2)
        self.assertEqual(r["row_count"], 3)

    def test_high_null_column_flagged(self):
        r = profile_csv("a,b\n1,\n2,\n3,9\n")
        self.assertEqual(r["high_null_columns"], ["b"])
        self.assertTrue(_col(r, "b")["high_null"])
        self.assertFalse(_col(r, "a")["high_null"])

    def test_high_null_threshold_is_configurable(self):
        r = profile_csv("a,b\n1,\n2,\n3,9\n", high_null_threshold=0.9)
        self.assertEqual(r["high_null_columns"], [])

    def test_high_null_in_short_column_without_minimum_rows(self):
        r = profile_csv("a,b\n1\n")
        self.assertEqual(r["high_null_columns"], ["b"])


class TestIsoDates(unittest.TestCase):
    def test_iso_date_column(self):
        r = profile_csv("d\n2024-01-02\n2023-12-31\n2024-02-29\n")
        c = _col(r, "d")
        self.assertEqual(c["inferred_type"], "iso_date")
        self.assertEqual((c["min"], c["max"]), ("2023-12-31", "2024-02-29"))
        self.assertEqual(r["type_drift"], [])

    def test_invalid_calendar_date_is_string(self):
        r = profile_csv("d\n2024-01-02\n2024-02-30\n2024-03-04\n")
        self.assertEqual(_col(r, "d")["inferred_type"], "iso_date")
        d = r["type_drift"]
        self.assertEqual([(x["line"], x["actual_type"]) for x in d], [(3, "string")])

    def test_slash_date_is_not_iso(self):
        r = profile_csv("d\n2024/01/02\n2024/01/03\n")
        self.assertEqual(_col(r, "d")["inferred_type"], "string")


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_reported_with_line(self):
        r = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            r["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_short_row_counts_missing_cells_as_null(self):
        r = profile_csv("a,b\n1,2\n3\n")
        self.assertEqual(_col(r, "b")["null_count"], 1)

    def test_quoted_multiline_record_starts_on_its_line(self):
        r = profile_csv('a,b\n1,"x\ny"\n2\n')
        self.assertEqual(r["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])

    def test_blank_lines_are_skipped_but_counted(self):
        r = profile_csv("a,b\n\n1,2\n\n3\n")
        self.assertEqual(r["row_count"], 2)
        self.assertEqual(r["ragged_rows"], [{"line": 5, "expected": 2, "actual": 1}])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_names_reported(self):
        r = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            r["duplicate_headers"],
            [{"name": "id", "indexes": [0, 2], "line": 1}],
        )
        self.assertEqual([c["name"] for c in r["columns"]], ["id", "name", "id"])

    def test_unique_headers_not_reported(self):
        self.assertEqual(profile_csv("a,b\n1,2\n")["duplicate_headers"], [])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        r = profile_csv("")
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["row_count"], 0)
        self.assertIsNone(r["header_line"])
        self.assertEqual(r["type_drift"], [])
        self.assertEqual(r["ragged_rows"], [])

    def test_whitespace_only_text(self):
        r = profile_csv("\n\n  \n")
        self.assertEqual(r["column_count"], 0)
        self.assertEqual(r["row_count"], 0)

    def test_header_only(self):
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(_col(r, "a")["null_rate"], 0.0)
        self.assertEqual(r["high_null_columns"], [])

    def test_all_null_column_is_string(self):
        r = profile_csv("a,b\n1,\n2,\n")
        c = _col(r, "b")
        self.assertEqual(c["inferred_type"], "string")
        self.assertEqual(c["null_rate"], 1.0)
        self.assertEqual(c["distinct_count"], 0)
        self.assertIsNone(c["min"])


class TestDialectAndReport(unittest.TestCase):
    def test_sniffed_semicolon_dialect(self):
        r = profile_csv("a;b;c\n1;2;3\n4;5;6\n7;8;9\n")
        self.assertEqual(r["dialect"]["delimiter"], ";")
        self.assertEqual(r["column_count"], 3)

    def test_explicit_delimiter_overrides_sniffing(self):
        r = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(r["dialect"]["delimiter"], "|")
        self.assertEqual(r["column_count"], 2)

    def test_invalid_arguments_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="ab")
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)

    def test_report_is_json_serializable_and_deterministic(self):
        text = "z,a,m\n1,2024-01-01,x\n2,,y\nq\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(
            json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True)
        )
        self.assertEqual([c["index"] for c in first["columns"]], [0, 1, 2])
        self.assertEqual([c["name"] for c in first["columns"]], ["z", "a", "m"])


if __name__ == "__main__":
    unittest.main()
