import json
import unittest

from repo_ready.csv_profiler_d25o6a_039 import profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class TestTypeInference(unittest.TestCase):
    def test_int_column(self):
        r = profile_csv("n\n1\n2\n-3\n")
        c = _col(r, "n")
        self.assertEqual(c["type"], "int")
        self.assertEqual((c["min"], c["max"]), (-3, 2))
        self.assertEqual(c["distinct_count"], 3)

    def test_float_column_bounds(self):
        c = _col(profile_csv("x\n1.5\n.25\n2e1\n"), "x")
        self.assertEqual(c["type"], "float")
        self.assertEqual((c["min"], c["max"]), (0.25, 20.0))

    def test_int_counts_as_float_once_column_holds_float(self):
        r = profile_csv("x\n1.5\n2\n3\n")
        self.assertEqual(_col(r, "x")["type"], "float")
        self.assertEqual(r["anomalies"]["type_drift"], [])

    def test_bool_column(self):
        c = _col(profile_csv("b\ntrue\nFALSE\nTrue\n"), "b")
        self.assertEqual(c["type"], "bool")
        self.assertIsNone(c["min"])
        self.assertIsNone(c["max"])

    def test_string_column_bounds(self):
        c = _col(profile_csv("s\nbanana\napple\n"), "s")
        self.assertEqual(c["type"], "string")
        self.assertEqual((c["min"], c["max"]), ("apple", "banana"))

    def test_mixed_types_most_common_decides(self):
        r = profile_csv("v\n1\n2\nx\n3\n")
        self.assertEqual(_col(r, "v")["type"], "int")
        drift = r["anomalies"]["type_drift"]
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["value"], "x")
        self.assertEqual(drift[0]["expected_type"], "int")
        self.assertEqual(drift[0]["observed_type"], "string")

    def test_short_column_drift_is_reported(self):
        r = profile_csv("v\n1\n2\nx\n3\n")
        self.assertEqual([d["line"] for d in r["anomalies"]["type_drift"]], [4])

    def test_float_majority_flags_string_and_not_ints(self):
        r = profile_csv("v\n1.0\n2\n3.5\nnope\n")
        self.assertEqual(_col(r, "v")["type"], "float")
        self.assertEqual(
            [(d["line"], d["value"]) for d in r["anomalies"]["type_drift"]],
            [(5, "nope")],
        )

    def test_tie_resolves_to_more_general_type(self):
        r = profile_csv("v\n1\nabc\n")
        self.assertEqual(_col(r, "v")["type"], "string")
        self.assertEqual([d["line"] for d in r["anomalies"]["type_drift"]], [2])

    def test_null_rate_and_distinct_count(self):
        r = profile_csv("a,b\n1,\n2,  \n,x\n1,x\n")
        a, b = _col(r, "a"), _col(r, "b")
        self.assertEqual(a["null_count"], 1)
        self.assertEqual(a["null_rate"], 0.25)
        self.assertEqual(a["distinct_count"], 2)
        self.assertEqual(b["null_count"], 2)
        self.assertEqual(b["null_rate"], 0.5)
        self.assertEqual(b["distinct_count"], 1)
        self.assertEqual(b["type"], "string")
        self.assertEqual(r["row_count"], 4)


class TestIsoDates(unittest.TestCase):
    def test_iso_date_column(self):
        c = _col(profile_csv("d\n2024-01-31\n1999-12-01\n"), "d")
        self.assertEqual(c["type"], "iso_date")
        self.assertEqual((c["min"], c["max"]), ("1999-12-01", "2024-01-31"))

    def test_invalid_calendar_date_is_not_iso_date(self):
        c = _col(profile_csv("d\n2024-02-30\n2024-02-28\n2024-03-01\n"), "d")
        self.assertEqual(c["type"], "iso_date")
        r = profile_csv("d\n2024-02-28\n2024-02-30\n")
        self.assertEqual(_col(r, "d")["type"], "string")

    def test_slash_dates_are_strings(self):
        self.assertEqual(_col(profile_csv("d\n01/02/2024\n"), "d")["type"], "string")

    def test_iso_date_drift_line(self):
        r = profile_csv("d\n2024-01-01\nlater\n2024-01-03\n")
        self.assertEqual(
            [(d["line"], d["observed_type"]) for d in r["anomalies"]["type_drift"]],
            [(3, "string")],
        )


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_lines(self):
        r = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            r["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_missing_trailing_cell_counts_as_null(self):
        r = profile_csv("a,b\n1,2\n3\n")
        self.assertEqual(_col(r, "b")["null_count"], 1)
        self.assertEqual(r["row_count"], 2)

    def test_blank_lines_are_skipped_but_keep_line_numbers(self):
        r = profile_csv("a,b\n1,2\n\n3\n")
        self.assertEqual(r["row_count"], 2)
        self.assertEqual(r["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])

    def test_quoted_multiline_record_reports_start_line(self):
        r = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual(r["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reported(self):
        r = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            r["anomalies"]["duplicate_headers"],
            [{"name": "id", "indices": [0, 2], "line": 1}],
        )

    def test_duplicate_columns_still_profiled_by_position(self):
        r = profile_csv("id,name,id\n1,a,2\n3,b,4\n5,c,x\n")
        self.assertEqual([c["name"] for c in r["columns"]], ["id", "name", "id"])
        self.assertEqual(r["columns"][2]["type"], "int")
        self.assertEqual(
            [(d["line"], d["column"], d["index"]) for d in r["anomalies"]["type_drift"]],
            [(4, "id", 2)],
        )

    def test_unique_headers_not_reported(self):
        self.assertEqual(profile_csv("a,b\n1,2\n")["anomalies"]["duplicate_headers"], [])


class TestHighNullAndDrift(unittest.TestCase):
    def test_high_null_column_flagged_at_threshold(self):
        r = profile_csv("a,b\n1,\n2,\n3,x\n4,\n")
        self.assertEqual(
            r["anomalies"]["high_null_columns"],
            [{"name": "b", "index": 1, "null_rate": 0.75}],
        )

    def test_custom_null_threshold(self):
        r = profile_csv("a,b\n1,\n2,x\n", null_threshold=0.5)
        self.assertEqual([h["name"] for h in r["anomalies"]["high_null_columns"]], ["b"])
        r = profile_csv("a,b\n1,\n2,x\n", null_threshold=0.6)
        self.assertEqual(r["anomalies"]["high_null_columns"], [])

    def test_no_rows_no_high_null_flags(self):
        r = profile_csv("a,b\n")
        self.assertEqual(r["anomalies"]["high_null_columns"], [])
        self.assertEqual(_col(r, "a")["null_rate"], 0.0)

    def test_drift_line_numbers_are_exact(self):
        r = profile_csv("a\n1\n2\n\n3\nzz\n")
        self.assertEqual([d["line"] for d in r["anomalies"]["type_drift"]], [6])


class TestDialect(unittest.TestCase):
    def test_semicolon_detected(self):
        r = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(r["dialect"]["delimiter"], ";")
        self.assertEqual(_col(r, "b")["max"], 4)

    def test_tab_detected(self):
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")

    def test_explicit_delimiter_overrides(self):
        r = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(r["dialect"]["delimiter"], "|")
        self.assertEqual(len(r["columns"]), 2)

    def test_invalid_arguments_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n", delimiter="ab")
        with self.assertRaises(ValueError):
            profile_csv("a\n", null_threshold=1.5)
        with self.assertRaises(TypeError):
            profile_csv(b"a\n")


class TestEmptyInputs(unittest.TestCase):
    def test_empty_string(self):
        r = profile_csv("")
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(r["anomalies"]["type_drift"], [])

    def test_only_blank_lines(self):
        self.assertEqual(profile_csv("\n\n\n")["row_count"], 0)

    def test_header_only(self):
        r = profile_csv("a,b\n")
        self.assertEqual([c["name"] for c in r["columns"]], ["a", "b"])
        c = _col(r, "a")
        self.assertEqual(c["type"], "string")
        self.assertEqual(c["distinct_count"], 0)
        self.assertIsNone(c["min"])
        self.assertIsNone(c["max"])

    def test_bom_is_ignored(self):
        self.assertEqual([c["name"] for c in profile_csv("\ufeffa,b\n1,2\n")["columns"]], ["a", "b"])


class TestDeterminism(unittest.TestCase):
    TEXT = "z,a,m\n1,2024-01-01,x\n2,2024-01-02\n,bad,3,4\n"

    def test_columns_follow_header_order(self):
        r = profile_csv(self.TEXT)
        self.assertEqual([c["name"] for c in r["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in r["columns"]], [0, 1, 2])

    def test_json_serializable_and_stable(self):
        first = json.dumps(profile_csv(self.TEXT), sort_keys=True)
        second = json.dumps(profile_csv(self.TEXT), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
