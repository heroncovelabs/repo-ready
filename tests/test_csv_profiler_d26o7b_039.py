import json
import unittest

from repo_ready.csv_profiler_d26o7b_039 import profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class TestTypeInference(unittest.TestCase):
    def test_int_column(self):
        r = profile_csv("n\n1\n-2\n+3\n")
        c = _col(r, "n")
        self.assertEqual(c["type"], "int")
        self.assertEqual((c["min"], c["max"]), (-2, 3))
        self.assertEqual(c["distinct_count"], 3)
        self.assertEqual(r["anomalies"]["type_drift"], [])

    def test_float_column_absorbs_int_cells(self):
        r = profile_csv("x\n1\n2.5\n3\n")
        c = _col(r, "x")
        self.assertEqual(c["type"], "float")
        self.assertEqual((c["min"], c["max"]), (1.0, 3.0))
        self.assertEqual(c["drift_count"], 0)
        self.assertEqual(r["anomalies"]["type_drift"], [])

    def test_bool_column(self):
        r = profile_csv("flag\nTrue\nfalse\nTRUE\n")
        c = _col(r, "flag")
        self.assertEqual(c["type"], "bool")
        self.assertIsNone(c["min"])
        self.assertIsNone(c["max"])

    def test_string_column_bounds_are_lexicographic(self):
        r = profile_csv("s\nbanana\napple\ncherry\n")
        c = _col(r, "s")
        self.assertEqual(c["type"], "string")
        self.assertEqual((c["min"], c["max"]), ("apple", "cherry"))

    def test_mixed_types_per_column_and_null_rates(self):
        text = "id,score,active,name\n1,1.5,true,ann\n2,,false,\n3,2,true,bob\n"
        r = profile_csv(text)
        self.assertEqual(r["row_count"], 3)
        self.assertEqual(r["column_count"], 4)
        self.assertEqual([c["name"] for c in r["columns"]], ["id", "score", "active", "name"])
        self.assertEqual(_col(r, "id")["type"], "int")
        score = _col(r, "score")
        self.assertEqual(score["type"], "float")
        self.assertEqual(score["null_count"], 1)
        self.assertAlmostEqual(score["null_rate"], 1 / 3, places=6)
        self.assertEqual(_col(r, "active")["type"], "bool")
        self.assertEqual(_col(r, "name")["null_count"], 1)


class TestTypeDrift(unittest.TestCase):
    def test_short_column_minority_string_is_drift_with_line(self):
        r = profile_csv("v\n1\n2\nx\n3\n")
        c = _col(r, "v")
        self.assertEqual(c["type"], "int")
        self.assertEqual(c["drift_count"], 1)
        self.assertEqual(
            r["anomalies"]["type_drift"],
            [{"line": 4, "column": "v", "expected_type": "int",
              "found_type": "string", "value": "x"}],
        )

    def test_drift_line_numbers_are_exact_across_columns(self):
        text = "a,b\n1,x\n2,y\nz,w\n4,v\n"
        r = profile_csv(text)
        drift = r["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["column"], d["value"]) for d in drift],
                         [(4, "a", "z")])
        self.assertEqual(_col(r, "b")["type"], "string")
        self.assertEqual(_col(r, "b")["drift_count"], 0)

    def test_drift_line_accounts_for_blank_lines(self):
        r = profile_csv("v\n1\n\n2\nbad\n")
        self.assertEqual([d["line"] for d in r["anomalies"]["type_drift"]], [5])

    def test_drift_line_accounts_for_multiline_quoted_field(self):
        r = profile_csv('a,b\n"multi\nline",1\nq,2\nr,oops\ns,4\n')
        drift = r["anomalies"]["type_drift"]
        self.assertEqual([d["line"] for d in drift], [5])
        self.assertEqual(drift[0]["column"], "b")
        self.assertEqual(drift[0]["expected_type"], "int")
        self.assertEqual(_col(r, "a")["type"], "string")
        self.assertEqual(_col(r, "a")["drift_count"], 0)

    def test_majority_decides_type(self):
        r = profile_csv("v\nx\n1\n2\n")
        c = _col(r, "v")
        self.assertEqual(c["type"], "int")
        self.assertEqual([d["value"] for d in r["anomalies"]["type_drift"]], ["x"])

    def test_int_drift_in_float_column_is_not_reported_as_drift(self):
        r = profile_csv("v\n1.5\n1\n2.5\nzz\n")
        drift = r["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["found_type"]) for d in drift], [(5, "string")])

    def test_drift_count_matches_reported_drift(self):
        r = profile_csv("v\n1\nx\n2\ny\n")
        # tie between int (1, 2) and string (x, y): first-seen int wins
        self.assertEqual(_col(r, "v")["type"], "int")
        self.assertEqual(_col(r, "v")["drift_count"], 2)
        self.assertEqual([d["line"] for d in r["anomalies"]["type_drift"]], [3, 5])


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_lines(self):
        r = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            r["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "found": 2},
             {"line": 4, "expected": 3, "found": 4}],
        )

    def test_short_row_counts_missing_cells_as_null(self):
        r = profile_csv("a,b\n1,2\n3\n")
        c = _col(r, "b")
        self.assertEqual(c["null_count"], 1)
        self.assertEqual(c["type"], "int")

    def test_blank_lines_are_not_ragged(self):
        r = profile_csv("a,b\n1,2\n\n3,4\n")
        self.assertEqual(r["anomalies"]["ragged_rows"], [])
        self.assertEqual(r["row_count"], 2)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reported_with_columns_and_line(self):
        r = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            r["anomalies"]["duplicate_headers"],
            [{"name": "id", "columns": [1, 3], "lines": [1]}],
        )
        self.assertEqual([c["name"] for c in r["columns"]], ["id", "name", "id"])

    def test_no_duplicates_when_names_unique(self):
        self.assertEqual(profile_csv("a,b\n1,2\n")["anomalies"]["duplicate_headers"], [])


class TestHighNull(unittest.TestCase):
    def test_high_null_column_flagged_at_default_threshold(self):
        r = profile_csv("a,b\n1,\n2,\n3,9\n4,\n")
        self.assertEqual(
            r["anomalies"]["high_null_columns"],
            [{"index": 2, "name": "b", "null_rate": 0.75}],
        )

    def test_threshold_is_configurable(self):
        text = "a,b\n1,\n2,9\n3,8\n4,7\n"
        self.assertEqual(profile_csv(text)["anomalies"]["high_null_columns"], [])
        flagged = profile_csv(text, high_null_threshold=0.25)["anomalies"]["high_null_columns"]
        self.assertEqual([d["name"] for d in flagged], ["b"])


class TestIsoDates(unittest.TestCase):
    def test_iso_date_column_and_bounds(self):
        r = profile_csv("d\n2024-01-05\n2023-12-31\n2024-02-29\n")
        c = _col(r, "d")
        self.assertEqual(c["type"], "iso_date")
        self.assertEqual((c["min"], c["max"]), ("2023-12-31", "2024-02-29"))
        self.assertEqual(r["anomalies"]["type_drift"], [])

    def test_impossible_date_is_string_not_iso_date(self):
        r = profile_csv("d\n2024-01-05\n2023-02-30\n2024-01-06\n")
        self.assertEqual(_col(r, "d")["type"], "iso_date")
        drift = r["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["found_type"]) for d in drift], [(3, "string")])

    def test_slash_dates_are_not_iso(self):
        r = profile_csv("d\n2024/01/05\n2024/01/06\n")
        self.assertEqual(_col(r, "d")["type"], "string")


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        r = profile_csv("")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(r["column_count"], 0)
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["anomalies"]["type_drift"], [])

    def test_only_blank_lines(self):
        r = profile_csv("\n\n  \n")
        self.assertEqual(r["column_count"], 0)
        self.assertEqual(r["columns"], [])

    def test_header_only(self):
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(r["column_count"], 2)
        c = _col(r, "a")
        self.assertEqual((c["type"], c["null_rate"], c["null_count"]), ("string", 0.0, 0))
        self.assertEqual(r["anomalies"]["high_null_columns"], [])

    def test_all_null_column(self):
        r = profile_csv("a,b\n1,\n2,  \n")
        c = _col(r, "b")
        self.assertEqual(c["null_rate"], 1.0)
        self.assertEqual(c["distinct_count"], 0)
        self.assertIsNone(c["min"])


class TestDialectAndDeterminism(unittest.TestCase):
    def test_semicolon_dialect_detected(self):
        r = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(r["dialect"]["delimiter"], ";")
        self.assertEqual([c["name"] for c in r["columns"]], ["a", "b"])

    def test_explicit_delimiter_overrides_detection(self):
        r = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(r["dialect"]["delimiter"], "|")
        self.assertEqual(_col(r, "b")["type"], "int")

    def test_report_is_json_serializable_and_repeatable(self):
        text = "id,when,v\n1,2024-01-01,1.0\n2,2024-01-02,x\n2,,3\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        self.assertEqual([c["index"] for c in first["columns"]], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
