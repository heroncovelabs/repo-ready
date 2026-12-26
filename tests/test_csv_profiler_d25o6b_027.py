import json
import unittest

from repo_ready.csv_profiler_d25o6b_027 import profile_csv, report_to_json


def column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


class TestColumnTypes(unittest.TestCase):
    def test_mixed_types_are_inferred_per_column(self) -> None:
        report = profile_csv(
            "i,f,b,d,s\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2.5,False,2024-02-03,beta\n"
            "3,3.5,TRUE,2024-03-04,gamma\n"
        )
        self.assertEqual(column(report, "i")["type"], "int")
        self.assertEqual(column(report, "f")["type"], "float")
        self.assertEqual(column(report, "b")["type"], "bool")
        self.assertEqual(column(report, "d")["type"], "iso_date")
        self.assertEqual(column(report, "s")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_int_counts_as_float_once_column_holds_float(self) -> None:
        report = profile_csv("v\n1\n2\n3.5\n")
        col = column(report, "v")
        self.assertEqual(col["type"], "float")
        self.assertEqual(col["min"], 1.0)
        self.assertEqual(col["max"], 3.5)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_most_common_type_wins_and_others_are_drift(self) -> None:
        report = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": "n",
                    "column_index": 0,
                    "value": "x",
                    "expected_type": "int",
                    "actual_type": "string",
                }
            ],
        )

    def test_short_column_still_reports_drift(self) -> None:
        report = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(
            [d["line"] for d in report["anomalies"]["type_drift"]], [4]
        )

    def test_drift_lines_are_exact_with_blank_lines_and_quoted_newlines(self) -> None:
        # Record 1 spans lines 2-3 and starts on line 2; line 4 is blank.
        text = 'a,b\n"x\ny",1\n\n2,2\n3,z\n'
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 3)
        drift = report["anomalies"]["type_drift"]
        self.assertEqual(
            [(d["line"], d["column"], d["value"]) for d in drift],
            [(2, "a", "x\ny"), (6, "b", "z")],
        )

    def test_float_column_flags_non_numeric_cells(self) -> None:
        report = profile_csv("p\n1.5\nabc\n2.25\n")
        col = column(report, "p")
        self.assertEqual(col["type"], "float")
        self.assertEqual([d["line"] for d in report["anomalies"]["type_drift"]], [3])

    def test_tie_resolves_to_more_general_type(self) -> None:
        report = profile_csv("t\n1\nabc\n")
        self.assertEqual(column(report, "t")["type"], "string")
        self.assertEqual(
            [d["line"] for d in report["anomalies"]["type_drift"]], [2]
        )

    def test_null_rate_distinct_and_bounds(self) -> None:
        report = profile_csv("n,s\n5,b\n,a\n5,\n-2,b\n")
        n = column(report, "n")
        self.assertEqual(n["count"], 4)
        self.assertEqual(n["null_count"], 1)
        self.assertEqual(n["null_rate"], 0.25)
        self.assertEqual(n["distinct_count"], 2)
        self.assertEqual((n["min"], n["max"]), (-2, 5))
        s = column(report, "s")
        self.assertEqual(s["null_count"], 1)
        self.assertEqual(s["distinct_count"], 2)
        self.assertEqual((s["min"], s["max"]), ("a", "b"))

    def test_short_rows_count_missing_cells_as_null(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n")
        self.assertEqual(column(report, "b")["null_count"], 1)


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_reported_with_line_numbers(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_ragged_row_line_number_after_blank_line(self) -> None:
        report = profile_csv("a,b\n\n1\n")
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 2, "actual": 1}],
        )

    def test_well_formed_file_has_no_ragged_rows(self) -> None:
        self.assertEqual(profile_csv("a,b\n1,2\n")["anomalies"]["ragged_rows"], [])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_names_reported_with_indices(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "columns": [0, 2]}],
        )

    def test_duplicate_columns_are_still_profiled_in_order(self) -> None:
        report = profile_csv("x,x\n1,2\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["x", "x"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1])

    def test_unique_headers_have_no_duplicates(self) -> None:
        report = profile_csv("a,b\n1,2\n")
        self.assertEqual(report["anomalies"]["duplicate_headers"], [])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertIsNone(report["header_line"])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_whitespace_and_blank_lines_only(self) -> None:
        report = profile_csv("\n\n\n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only_has_zero_rows_and_no_high_null(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_invalid_parameters_raise(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="ab")
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestIsoDates(unittest.TestCase):
    def test_iso_dates_detected_with_bounds(self) -> None:
        report = profile_csv("d\n2024-02-29\n2023-12-31\n")
        col = column(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-12-31", "2024-02-29"))

    def test_invalid_calendar_date_is_string(self) -> None:
        report = profile_csv("d\n2024-02-30\n2024-01-01\n2024-01-02\n")
        self.assertEqual(column(report, "d")["type"], "iso_date")
        self.assertEqual(
            [d["value"] for d in report["anomalies"]["type_drift"]], ["2024-02-30"]
        )

    def test_date_text_in_other_format_is_drift(self) -> None:
        report = profile_csv("d\n2024-01-01\n01/02/2024\n2024-01-03\n")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["actual_type"]) for d in drift], [(3, "string")])


class TestHighNull(unittest.TestCase):
    def test_high_null_columns_reported(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(report["anomalies"]["high_null_columns"], ["b"])

    def test_threshold_is_configurable(self) -> None:
        text = "a,b\n1,\n2,x\n3,y\n"
        self.assertEqual(profile_csv(text)["anomalies"]["high_null_columns"], [])
        report = profile_csv(text, high_null_threshold=0.2)
        self.assertEqual(report["anomalies"]["high_null_columns"], ["b"])


class TestDeterminismAndJson(unittest.TestCase):
    TEXT = "z,a,m\n1,x,2024-01-01\n,y,\n2.5,,2024-01-02\n"

    def test_columns_keep_header_order(self) -> None:
        report = profile_csv(self.TEXT)
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])

    def test_report_is_json_serializable_and_stable(self) -> None:
        first = report_to_json(profile_csv(self.TEXT))
        second = report_to_json(profile_csv(self.TEXT))
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first), profile_csv(self.TEXT))

    def test_drift_list_sorted_by_line_then_column(self) -> None:
        report = profile_csv("a,b\n1,1\n2,2\n3,3\nx,y\nq,r\n")
        lines = [(d["line"], d["column_index"]) for d in report["anomalies"]["type_drift"]]
        self.assertEqual(lines, [(5, 0), (5, 1), (6, 0), (6, 1)])


if __name__ == "__main__":
    unittest.main()
