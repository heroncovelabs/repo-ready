import csv
import json
import unittest

from repo_ready.csv_profiler_d27o10c_128 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class MixedTypeTests(unittest.TestCase):
    def test_infers_int_float_bool_string(self):
        text = "i,f,b,s\n1,1.5,true,a\n2,2,false,b\n3,3.25,True,c\n"
        report = profile_csv(text)
        self.assertEqual(_col(report, "i")["type"], "int")
        self.assertEqual(_col(report, "f")["type"], "float")
        self.assertEqual(_col(report, "b")["type"], "bool")
        self.assertEqual(_col(report, "s")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_int_counts_as_float_once_column_holds_float(self):
        report = profile_csv("v\n1\n2.5\n3\n")
        col = _col(report, "v")
        self.assertEqual(col["type"], "float")
        self.assertEqual(report["anomalies"]["type_drift"], [])
        self.assertEqual(col["min"], 1.0)
        self.assertEqual(col["max"], 3.0)

    def test_majority_type_wins_and_other_cells_are_drift(self):
        report = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [{"line": 4, "column": "n", "value": "x",
              "expected_type": "int", "actual_type": "string"}],
        )

    def test_short_column_still_reports_drift(self):
        report = profile_csv("n\n1\n2\nx\n3")
        self.assertEqual(
            [d["line"] for d in report["anomalies"]["type_drift"]], [4]
        )

    def test_drift_lines_are_exact_with_multiline_quoted_cells(self):
        text = 'a,b\n"multi\nline",1\n2,3\nx,4\n'
        report = profile_csv(text)
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["column"]) for d in drift], [(4, "a")])

    def test_tie_resolves_to_more_general_type(self):
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(_col(report, "v")["type"], "string")
        self.assertEqual(
            [d["line"] for d in report["anomalies"]["type_drift"]], [2]
        )

    def test_null_rates_distinct_and_bounds(self):
        text = "a,b\n1,x\n,x\n3,\n  ,y\n"
        report = profile_csv(text)
        a = _col(report, "a")
        self.assertEqual(a["null_count"], 2)
        self.assertEqual(a["null_rate"], 0.5)
        self.assertEqual(a["distinct_count"], 2)
        self.assertEqual((a["min"], a["max"]), (1, 3))
        b = _col(report, "b")
        self.assertEqual(b["null_count"], 1)
        self.assertEqual(b["distinct_count"], 2)
        self.assertEqual((b["min"], b["max"]), ("x", "y"))

    def test_bool_has_no_bounds(self):
        col = _col(profile_csv("b\ntrue\nfalse\n"), "b")
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])


class RaggedRowTests(unittest.TestCase):
    def test_ragged_rows_reported_with_line_and_counts(self):
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2},
             {"line": 4, "expected": 3, "actual": 4}],
        )

    def test_missing_cells_count_as_nulls(self):
        report = profile_csv("a,b\n1,x\n2\n")
        self.assertEqual(_col(report, "b")["null_count"], 1)

    def test_blank_lines_are_skipped_not_ragged(self):
        report = profile_csv("a,b\n1,2\n\n3,4\n")
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"]["ragged_rows"], [])


class DuplicateHeaderTests(unittest.TestCase):
    def test_duplicate_headers_reported(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "indices": [0, 2], "lines": [1]}],
        )
        self.assertEqual(report["column_count"], 3)
        self.assertEqual([c["name"] for c in report["columns"]],
                         ["id", "name", "id"])

    def test_no_duplicates_when_names_unique(self):
        report = profile_csv("a,b\n1,2\n")
        self.assertEqual(report["anomalies"]["duplicate_headers"], [])


class HighNullTests(unittest.TestCase):
    def test_high_null_columns_above_threshold(self):
        report = profile_csv("a,b\n1,\n2,\n3,x\n4,\n")
        self.assertEqual(report["anomalies"]["high_null_columns"], ["b"])

    def test_threshold_is_strict_and_configurable(self):
        text = "a,b\n1,\n2,x\n"
        self.assertEqual(profile_csv(text)["anomalies"]["high_null_columns"], [])
        report = profile_csv(text, high_null_threshold=0.25)
        self.assertEqual(report["anomalies"]["high_null_columns"], ["b"])

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class EmptyInputTests(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 0)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_header_only(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(_col(report, "a")["null_rate"], 0.0)
        self.assertEqual(_col(report, "a")["type"], "string")

    def test_all_null_column_is_string(self):
        col = _col(profile_csv("a,b\n1,\n2,\n"), "b")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 1.0)
        self.assertIsNone(col["min"])

    def test_non_string_input_rejected(self):
        with self.assertRaises(TypeError):
            profile_csv(None)


class IsoDateTests(unittest.TestCase):
    def test_iso_dates_typed_with_chronological_bounds(self):
        report = profile_csv("d\n2024-03-01\n2023-12-31\n2024-01-15\n")
        col = _col(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_invalid_calendar_date_is_string(self):
        report = profile_csv("d\n2024-02-30\n2024-01-01\n2024-01-02\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(
            [(d["line"], d["value"]) for d in report["anomalies"]["type_drift"]],
            [(2, "2024-02-30")],
        )


class DialectAndReportTests(unittest.TestCase):
    def test_semicolon_delimiter_detected(self):
        report = profile_csv("a;b;c\n1;2;3\n4;5;6\n7;8;9\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["column_count"], 3)

    def test_explicit_delimiter_overrides_sniffing(self):
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report["dialect"]["delimiter"], "|")

    def test_columns_follow_header_order_and_json_serializable(self):
        report = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])
        first = json.dumps(report, sort_keys=True)
        second = json.dumps(profile_csv("z,a,m\n1,2,3\n"), sort_keys=True)
        self.assertEqual(first, second)

    def test_csv_error_raises_value_error_with_line(self):
        big = "x" * (csv.field_size_limit() + 1)
        with self.assertRaises(ValueError) as ctx:
            profile_csv(f"a\n1\n\"{big}\"\n")
        self.assertIn("line 3", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
