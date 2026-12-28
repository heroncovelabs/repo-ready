import json
import unittest

from repo_ready.csv_profiler_d27n2_128 import (
    profile_csv,
    profile_csv_json,
)


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class TestColumnTypes(unittest.TestCase):
    def test_mixed_types_per_column(self):
        text = "i,f,b,d,s\n1,1.5,true,2024-01-01,hello\n2,2.5,False,2024-02-01,world\n"
        report = profile_csv(text)
        self.assertEqual(_col(report, "i")["type"], "int")
        self.assertEqual(_col(report, "f")["type"], "float")
        self.assertEqual(_col(report, "b")["type"], "bool")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(_col(report, "s")["type"], "string")

    def test_int_counts_as_float_once_column_holds_float(self):
        report = profile_csv("v\n1\n2.5\n3\n")
        col = _col(report, "v")
        self.assertEqual(col["type"], "float")
        self.assertEqual(col["drift_count"], 0)
        self.assertEqual(report["anomalies"]["type_drift"], [])
        self.assertEqual(col["min"], 1.0)
        self.assertEqual(col["max"], 3.0)

    def test_int_bounds_null_rate_and_distinct_count(self):
        report = profile_csv("n\n5\n\n-2\n5\n")
        col = _col(report, "n")
        self.assertEqual(col["type"], "int")
        self.assertEqual(col["min"], -2)
        self.assertEqual(col["max"], 5)
        self.assertEqual(col["null_count"], 0)
        self.assertEqual(col["distinct_count"], 2)
        self.assertEqual(report["row_count"], 3)

    def test_null_rate_counts_empty_cells(self):
        report = profile_csv("a,b\n1,\n,x\n2,\n3,y\n")
        self.assertEqual(_col(report, "b")["null_count"], 2)
        self.assertEqual(_col(report, "b")["null_rate"], 0.5)
        self.assertEqual(_col(report, "a")["null_count"], 1)

    def test_all_null_column_is_string_without_bounds(self):
        report = profile_csv("a,b\n1,\n2,\n")
        col = _col(report, "b")
        self.assertEqual(col["type"], "string")
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])
        self.assertEqual(col["distinct_count"], 0)

    def test_string_bounds_are_lexicographic(self):
        report = profile_csv("s\nbanana\napple\ncherry\n")
        col = _col(report, "s")
        self.assertEqual((col["min"], col["max"]), ("apple", "cherry"))


class TestIsoDates(unittest.TestCase):
    def test_valid_iso_dates_typed_and_bounded(self):
        report = profile_csv("d\n2024-03-01\n2023-12-31\n2024-02-29\n")
        col = _col(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual(col["min"], "2023-12-31")
        self.assertEqual(col["max"], "2024-03-01")
        self.assertEqual(col["drift_count"], 0)

    def test_impossible_calendar_date_is_not_iso_date(self):
        report = profile_csv("d\n2024-01-01\n2024-02-30\n2024-03-01\n")
        col = _col(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual(col["drift_count"], 1)
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 3)
        self.assertEqual(report["anomalies"]["type_drift"][0]["value"], "2024-02-30")

    def test_non_iso_date_format_is_drift(self):
        report = profile_csv("d\n2024-01-01\n01/02/2024\n2024-01-03\n")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([d["line"] for d in drift], [3])


class TestRaggedRows(unittest.TestCase):
    def test_short_row_reported_with_line(self):
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8\n")
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}],
        )

    def test_long_row_reported_and_extra_cells_ignored(self):
        report = profile_csv("a,b\n1,2\n3,4,99\n")
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 2, "actual": 3}],
        )
        self.assertEqual(_col(report, "a")["type"], "int")
        self.assertEqual(_col(report, "a")["max"], 3)

    def test_ragged_line_numbers_account_for_quoted_newlines(self):
        report = profile_csv('a,b\n"x\ny",1\n5\n')
        self.assertEqual(report["anomalies"]["ragged_rows"][0]["line"], 4)

    def test_blank_lines_are_skipped_but_counted(self):
        report = profile_csv("a,b\n\n1,2\n3\n")
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"]["ragged_rows"][0]["line"], 4)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_names_reported(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "indices": [0, 2], "line": 1}],
        )

    def test_duplicate_header_columns_keep_their_own_profiles(self):
        report = profile_csv("x,x\n1,a\n2,b\n")
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1])
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual(report["columns"][1]["type"], "string")

    def test_header_names_are_stripped_before_duplicate_check(self):
        report = profile_csv(" a ,a\n1,2\n")
        self.assertEqual(report["header"]["names"], ["a", "a"])
        self.assertEqual(len(report["anomalies"]["duplicate_headers"]), 1)


class TestHighNullColumns(unittest.TestCase):
    def test_header_line_and_all_empty_cell_lines_reported(self):
        text = "a,b\n1,\n2,x\n3,\n,\n"
        report = profile_csv(text)
        (finding,) = report["anomalies"]["high_null_columns"]
        self.assertEqual(finding["column"], "b")
        self.assertEqual(finding["index"], 1)
        self.assertEqual(finding["header_line"], 1)
        self.assertEqual(finding["empty_lines"], [2, 4, 5])
        self.assertEqual(finding["null_rate"], 0.75)

    def test_short_rows_missing_cells_count_as_empty_lines(self):
        text = "a,b,c\n1,2,3\n4\n5,6\n7,8,9\n"
        report = profile_csv(text)
        by_col = {f["column"]: f for f in report["anomalies"]["high_null_columns"]}
        self.assertNotIn("b", by_col)
        self.assertEqual(by_col["c"]["empty_lines"], [3, 4])
        self.assertEqual(by_col["c"]["header_line"], 1)

    def test_threshold_is_inclusive_and_configurable(self):
        text = "a,b\n1,\n2,3\n"
        self.assertEqual(profile_csv(text)["anomalies"]["high_null_columns"][0]["column"], "b")
        self.assertEqual(
            profile_csv(text, high_null_threshold=0.6)["anomalies"]["high_null_columns"], []
        )

    def test_low_null_column_not_reported(self):
        report = profile_csv("a,b\n1,\n2,3\n3,4\n")
        self.assertEqual(report["anomalies"]["high_null_columns"], [])


class TestTypeDrift(unittest.TestCase):
    def test_short_column_drift_reported(self):
        report = profile_csv("v\n1\n2\nx\n3\n")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["value"], "x")
        self.assertEqual(drift[0]["expected_type"], "int")
        self.assertEqual(drift[0]["actual_type"], "string")
        self.assertEqual(_col(report, "v")["type"], "int")

    def test_majority_string_makes_numbers_drift(self):
        report = profile_csv("v\nx\n1\ny\nz\n")
        self.assertEqual(_col(report, "v")["type"], "string")
        self.assertEqual([d["line"] for d in report["anomalies"]["type_drift"]], [3])

    def test_tie_goes_to_earlier_type_in_order(self):
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(_col(report, "v")["type"], "int")
        self.assertEqual([d["line"] for d in report["anomalies"]["type_drift"]], [3])

    def test_drift_lines_are_per_column(self):
        report = profile_csv("a,b\n1,t\nq,2\n3,4\n")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["column"], d["line"]) for d in drift], [("a", 3), ("b", 2)])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertEqual(report["header"], {"names": [], "line": None})
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"]["ragged_rows"], [])
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_whitespace_and_blank_lines_only(self):
        report = profile_csv("\n\n   \n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only_has_zero_null_rate(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"]["high_null_columns"], [])


class TestDeterminismAndDialect(unittest.TestCase):
    TEXT = "b,a;x\n1,2\n3,4\n"

    def test_columns_follow_header_order(self):
        report = profile_csv("zeta,alpha,mid\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["zeta", "alpha", "mid"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_json_output_is_deterministic_and_round_trips(self):
        text = "a,b\n1,\n2,x\n"
        first = profile_csv_json(text)
        self.assertEqual(first, profile_csv_json(text))
        self.assertEqual(json.loads(first), profile_csv(text))

    def test_semicolon_dialect_sniffed(self):
        report = profile_csv("name;score;when\nann;1;2024-01-01\nbob;2;2024-01-02\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["header"]["names"], ["name", "score", "when"])
        self.assertEqual(_col(report, "score")["type"], "int")

    def test_default_dialect_for_single_column(self):
        report = profile_csv("only\n1\n2\n")
        self.assertEqual(report["dialect"]["delimiter"], ",")


if __name__ == "__main__":
    unittest.main()
