import json
import unittest

from repo_ready.csv_profiler_d26o7b_190 import profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class TestInferredTypes(unittest.TestCase):
    def test_mixed_types_are_inferred_per_column(self):
        text = (
            "i,f,b,d,s\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2.5,False,2024-01-03,beta\n"
            "3,3.5,TRUE,2024-01-04,gamma\n"
        )
        report = profile_csv(text)
        self.assertEqual(_col(report, "i")["type"], "int")
        self.assertEqual(_col(report, "f")["type"], "float")
        self.assertEqual(_col(report, "b")["type"], "bool")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(_col(report, "s")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_int_counts_as_float_once_column_holds_float(self):
        report = profile_csv("v\n1\n2.5\n3\n")
        column = _col(report, "v")
        self.assertEqual(column["type"], "float")
        self.assertEqual(column["type_counts"], {"float": 3})
        self.assertEqual(column["min"], 1.0)
        self.assertEqual(column["max"], 3.0)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_majority_type_decides_and_minority_cells_are_drift(self):
        report = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(_col(report, "n")["type"], "int")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual(
            drift,
            [
                {
                    "line": 4,
                    "column_index": 0,
                    "column": "n",
                    "value": "x",
                    "expected_type": "int",
                    "actual_type": "string",
                }
            ],
        )

    def test_short_column_minority_cell_is_drift(self):
        report = profile_csv("n\n1\n2\n")
        self.assertEqual(report["anomalies"]["type_drift"], [])
        report = profile_csv("n\n1\nx\n")
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual(
            [d["line"] for d in report["anomalies"]["type_drift"]], [3]
        )

    def test_no_minimum_share_or_row_count_for_drift(self):
        # A single cell of the wrong type in a two-row column is still drift.
        report = profile_csv("a\n2024-01-01\nnot-a-date\n")
        self.assertEqual(
            [d["line"] for d in report["anomalies"]["type_drift"]], [3]
        )

    def test_tie_goes_to_type_seen_first(self):
        report = profile_csv("t\n1\nx\n")
        self.assertEqual(_col(report, "t")["type"], "int")
        report = profile_csv("t\nx\n1\n")
        self.assertEqual(_col(report, "t")["type"], "string")

    def test_non_finite_float_text_is_string(self):
        report = profile_csv("v\n1.5\nnan\ninf\n1e999\n")
        self.assertEqual(_col(report, "v")["type"], "string")
        self.assertEqual(
            _col(report, "v")["type_counts"], {"float": 1, "string": 3}
        )

    def test_invalid_iso_date_is_string(self):
        report = profile_csv("d\n2024-02-30\n2024-01-01\n2024-01-02\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(
            [d["value"] for d in report["anomalies"]["type_drift"]],
            ["2024-02-30"],
        )


class TestIsoDates(unittest.TestCase):
    def test_iso_dates_detected_with_bounds_in_date_order(self):
        report = profile_csv("when\n2025-12-31\n2024-02-29\n2025-01-01\n")
        column = _col(report, "when")
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual(column["min"], "2024-02-29")
        self.assertEqual(column["max"], "2025-12-31")
        self.assertEqual(column["distinct_count"], 3)

    def test_leap_day_is_validated(self):
        report = profile_csv("d\n2023-02-29\n2024-02-29\n2024-03-01\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(
            [d["value"] for d in report["anomalies"]["type_drift"]],
            ["2023-02-29"],
        )

    def test_datetime_text_is_not_iso_date(self):
        report = profile_csv("d\n2024-01-01T10:00:00\n2024-01-01\n2024-01-02\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(len(report["anomalies"]["type_drift"]), 1)


class TestNullsDistinctAndBounds(unittest.TestCase):
    def test_null_rate_and_distinct_count(self):
        report = profile_csv("a,b\n1,x\n,x\n3,\n,y\n")
        a = _col(report, "a")
        self.assertEqual(a["null_count"], 2)
        self.assertEqual(a["null_rate"], 0.5)
        self.assertEqual(a["distinct_count"], 2)
        self.assertEqual((a["min"], a["max"]), (1, 3))
        b = _col(report, "b")
        self.assertEqual(b["null_count"], 1)
        self.assertEqual(b["distinct_count"], 2)

    def test_bool_column_has_no_bounds(self):
        report = profile_csv("b\ntrue\nfalse\n")
        self.assertIsNone(_col(report, "b")["min"])
        self.assertIsNone(_col(report, "b")["max"])

    def test_string_bounds_are_lexicographic(self):
        report = profile_csv("s\nbanana\napple\ncherry\n")
        self.assertEqual(_col(report, "s")["min"], "apple")
        self.assertEqual(_col(report, "s")["max"], "cherry")

    def test_drift_cells_do_not_affect_bounds(self):
        report = profile_csv("n\n5\n7\nx\n")
        column = _col(report, "n")
        self.assertEqual((column["min"], column["max"]), (5, 7))


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_reported_with_exact_lines(self):
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n10,11,12\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_ragged_rows_are_excluded_from_column_stats(self):
        report = profile_csv("a,b\n1,2\n9\nx,y,z\n3,4\n")
        self.assertEqual(report["rows"], 4)
        self.assertEqual(report["well_formed_rows"], 2)
        self.assertEqual(_col(report, "a")["max"], 3)
        self.assertEqual(_col(report, "a")["null_count"], 0)

    def test_blank_lines_are_ignored_and_keep_line_numbers(self):
        report = profile_csv("a\n1\n\n2\nx\n")
        self.assertEqual(report["rows"], 3)
        self.assertEqual(report["anomalies"]["ragged_rows"], [])
        self.assertEqual(
            [d["line"] for d in report["anomalies"]["type_drift"]], [5]
        )

    def test_multiline_quoted_field_reports_record_start_line(self):
        text = 'a,b\n1,"two\nlines"\n2,"x"\n3,"y"\n'
        report = profile_csv(text)
        self.assertEqual(report["rows"], 3)
        self.assertEqual(report["anomalies"]["ragged_rows"], [])
        self.assertEqual(
            [d["line"] for d in report["anomalies"]["type_drift"]], []
        )
        bad = profile_csv('a\n1\n2\n3\n"4\n5"\n')
        self.assertEqual(
            [d["line"] for d in bad["anomalies"]["type_drift"]], [5]
        )


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_headers_reported_with_all_columns(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "columns": [0, 2], "line": 1}],
        )

    def test_duplicate_columns_are_still_profiled_in_order(self):
        report = profile_csv("x,y,x\n1,a,2\n3,b,4\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["x", "y", "x"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])
        self.assertEqual(report["columns"][2]["max"], 4)

    def test_unique_headers_report_no_duplicates(self):
        report = profile_csv("a,b\n1,2\n")
        self.assertEqual(report["anomalies"]["duplicate_headers"], [])


class TestHighNullColumns(unittest.TestCase):
    def test_high_null_column_flagged_at_default_threshold(self):
        report = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"index": 1, "name": "b", "null_rate": 2 / 3}],
        )

    def test_threshold_is_configurable(self):
        text = "a,b\n1,\n2,x\n3,y\n4,z\n"
        self.assertEqual(profile_csv(text)["anomalies"]["high_null_columns"], [])
        flagged = profile_csv(text, high_null_threshold=0.25)
        self.assertEqual(
            [c["name"] for c in flagged["anomalies"]["high_null_columns"]],
            ["b"],
        )

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=0)
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["rows"], 0)
        self.assertEqual(
            report["anomalies"],
            {
                "ragged_rows": [],
                "duplicate_headers": [],
                "high_null_columns": [],
                "type_drift": [],
            },
        )

    def test_only_blank_lines(self):
        report = profile_csv("\n\n\n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["rows"], 0)

    def test_header_only_has_string_columns_without_stats(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["rows"], 0)
        self.assertEqual(
            [(c["name"], c["type"], c["null_rate"]) for c in report["columns"]],
            [("a", "string", 0.0), ("b", "string", 0.0)],
        )
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_empty_cells_only_column_is_all_null(self):
        report = profile_csv("a,b\n1,\n2,  \n")
        b = _col(report, "b")
        self.assertEqual(b["null_count"], 2)
        self.assertEqual(b["type"], "string")
        self.assertIsNone(b["min"])
        self.assertEqual(b["distinct_count"], 0)

    def test_custom_delimiter(self):
        report = profile_csv("a;b\n1;x\n2;y\n", delimiter=";")
        self.assertEqual(report["delimiter"], ";")
        self.assertEqual(_col(report, "a")["type"], "int")


class TestDeterministicReport(unittest.TestCase):
    TEXT = "b,a,c\n2,x,2024-01-01\n1,y,bad\n,z,2024-01-03\n5,4,\n"

    def test_columns_follow_header_order(self):
        report = profile_csv(self.TEXT)
        self.assertEqual([c["name"] for c in report["columns"]], ["b", "a", "c"])

    def test_report_is_json_serializable_and_stable(self):
        first = profile_csv(self.TEXT)
        second = profile_csv(self.TEXT)
        self.assertEqual(first, second)
        dumped = json.dumps(first, sort_keys=True)
        self.assertEqual(json.loads(dumped), first)
        self.assertEqual(json.dumps(second, sort_keys=True), dumped)

    def test_crlf_and_bom_do_not_change_result(self):
        plain = profile_csv("a,b\n1,2\n3,4\n")
        variant = profile_csv("\ufeffa,b\r\n1,2\r\n3,4\r\n")
        self.assertEqual(plain, variant)


if __name__ == "__main__":
    unittest.main()
