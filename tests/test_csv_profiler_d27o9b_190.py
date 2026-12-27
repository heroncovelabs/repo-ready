import json
import unittest

from repo_ready.csv_profiler_d27o9b_190 import profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class TestInference(unittest.TestCase):
    def test_mixed_types_per_column(self):
        text = (
            "i,f,b,d,s\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2,False,2024-02-03,beta\n"
            "3,,TRUE,2024-03-04,\n"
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
        col = _col(report, "v")
        self.assertEqual(col["type"], "float")
        self.assertEqual(col["min"], 1.0)
        self.assertEqual(col["max"], 3.0)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_null_rate_distinct_and_bounds(self):
        report = profile_csv("n,s\n5,x\n,x\n-2,\n5,y\n")
        n = _col(report, "n")
        self.assertEqual(n["non_null_count"], 3)
        self.assertEqual(n["null_count"], 1)
        self.assertEqual(n["null_rate"], 0.25)
        self.assertEqual(n["distinct_count"], 2)
        self.assertEqual((n["min"], n["max"]), (-2, 5))
        s = _col(report, "s")
        self.assertEqual(s["distinct_count"], 2)
        self.assertEqual((s["min"], s["max"]), ("x", "y"))

    def test_bool_column_has_no_bounds(self):
        col = _col(profile_csv("b\ntrue\nfalse\n"), "b")
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])

    def test_non_finite_number_is_string(self):
        col = _col(profile_csv("x\n1e400\nnan\n"), "x")
        self.assertEqual(col["type"], "string")

    def test_dialect_detects_semicolon(self):
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["column_count"], 2)

    def test_quoted_multiline_field_keeps_line_numbers(self):
        text = 'a,b\n"x\ny",1\n"p",2\n"q",zz\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["value"]) for d in drift], [(5, "zz")])


class TestISODates(unittest.TestCase):
    def test_valid_iso_dates_infer_iso_date_with_text_bounds(self):
        col = _col(profile_csv("d\n2024-03-01\n2023-12-31\n"), "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-12-31", "2024-03-01"))

    def test_impossible_date_is_string(self):
        col = _col(profile_csv("d\n2024-02-30\n2024-01-01\n"), "d")
        self.assertEqual(col["type"], "string")
        report = profile_csv("d\n2024-02-30\n2024-01-01\n2024-01-02\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(
            [(d["line"], d["value"]) for d in report["anomalies"]["type_drift"]],
            [(2, "2024-02-30")],
        )

    def test_non_iso_date_format_is_drift(self):
        report = profile_csv("d\n2024-01-01\n01/02/2024\n2024-01-03\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual(
            [(d["line"], d["value"], d["expected_type"]) for d in drift],
            [(3, "01/02/2024", "iso_date")],
        )


class TestTypeDrift(unittest.TestCase):
    def test_short_column_drift_is_reported(self):
        report = profile_csv("c\n1\n2\nx\n3\n")
        self.assertEqual(_col(report, "c")["type"], "int")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual(
            drift,
            [{"line": 4, "column": 1, "value": "x", "expected_type": "int"}],
        )

    def test_drift_line_numbers_are_physical_and_one_based(self):
        text = "a,b\n\n1,5\n2,6\n3,oops\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [(d["line"], d["column"]) for d in report["anomalies"]["type_drift"]],
            [(5, 2)],
        )

    def test_majority_type_is_chosen_even_when_first_cell_differs(self):
        report = profile_csv("v\nx\n1\n2\n3\n")
        self.assertEqual(_col(report, "v")["type"], "int")
        self.assertEqual(
            [d["line"] for d in report["anomalies"]["type_drift"]], [2]
        )

    def test_string_majority_marks_numbers_as_drift(self):
        report = profile_csv("v\na\nb\n7\n")
        self.assertEqual(_col(report, "v")["type"], "string")
        self.assertEqual(
            [(d["line"], d["value"]) for d in report["anomalies"]["type_drift"]],
            [(4, "7")],
        )


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_lines(self):
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_short_row_missing_cell_counts_as_null(self):
        report = profile_csv("a,b\n1,2\n3\n")
        b = _col(report, "b")
        self.assertEqual(b["null_count"], 1)
        self.assertEqual(b["null_rate"], 0.5)

    def test_long_row_extra_cells_are_not_profiled(self):
        report = profile_csv("a\n1\n2,zzz\n")
        self.assertEqual(report["column_count"], 1)
        self.assertEqual(report["dialect"]["delimiter"], ",")
        self.assertEqual(_col(report, "a")["type"], "int")
        self.assertEqual(report["anomalies"]["type_drift"], [])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_names_reported_with_positions(self):
        report = profile_csv("id,x,id,x,y\n1,2,3,4,5\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "columns": [1, 3]}, {"name": "x", "columns": [2, 4]}],
        )

    def test_duplicate_columns_still_profiled_in_order(self):
        report = profile_csv("k,k\na,1\nb,2\n")
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2])
        self.assertEqual([c["name"] for c in report["columns"]], ["k", "k"])
        self.assertEqual(_col_at(report, 2)["type"], "int")

    def test_unique_headers_report_nothing(self):
        report = profile_csv("a,b\n1,2\n")
        self.assertEqual(report["anomalies"]["duplicate_headers"], [])


def _col_at(report, index):
    return report["columns"][index - 1]


class TestHighNull(unittest.TestCase):
    def test_high_null_columns_reported(self):
        report = profile_csv("a,b\n1,\n2,\n3,x\n4,\n")
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"index": 2, "name": "b", "null_rate": 0.75}],
        )

    def test_threshold_is_inclusive_and_configurable(self):
        text = "a,b\n1,\n2,x\n"
        self.assertEqual(
            profile_csv(text)["anomalies"]["high_null_columns"],
            [{"index": 2, "name": "b", "null_rate": 0.5}],
        )
        self.assertEqual(
            profile_csv(text, high_null_threshold=0.6)["anomalies"]["high_null_columns"],
            [],
        )


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 0)
        self.assertEqual(
            report["anomalies"],
            {
                "ragged_rows": [],
                "duplicate_headers": [],
                "high_null_columns": [],
                "type_drift": [],
            },
        )

    def test_blank_lines_only(self):
        report = profile_csv("\n\n")
        self.assertEqual(report["columns"], [])

    def test_header_only_has_zero_rates_and_no_bounds(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        a = _col(report, "a")
        self.assertEqual(a["null_rate"], 0.0)
        self.assertEqual(a["type"], "string")
        self.assertIsNone(a["min"])
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)

    def test_csv_error_raises_value_error_with_line(self):
        text = "a\n1\n" + "x" * 140000 + "\n"
        with self.assertRaises(ValueError) as ctx:
            profile_csv(text)
        self.assertIn("line 3", str(ctx.exception))


class TestDeterminism(unittest.TestCase):
    def test_report_is_json_serializable_and_repeatable(self):
        text = "b,a,b\n1,2.5,x\n,y,\n3,z\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(
            json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True)
        )
        self.assertEqual([c["name"] for c in first["columns"]], ["b", "a", "b"])


if __name__ == "__main__":
    unittest.main()
