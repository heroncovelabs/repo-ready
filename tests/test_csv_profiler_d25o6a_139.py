"""Unit tests for repo_ready.csv_profiler_d25o6a_139."""

from __future__ import annotations

import json
import unittest

from repo_ready.csv_profiler_d25o6a_139 import profile_csv


def _col(report: dict, name: str) -> dict:
    for column in report["columns"]:
        if column["name"] == name:
            return column
    raise AssertionError(f"no column {name!r}")


class MixedTypeTests(unittest.TestCase):
    def test_infers_each_type(self) -> None:
        text = "i,f,b,d,s\n1,1.5,true,2024-01-02,hello\n-3,2e3,False,2023-12-31,world\n"
        report = profile_csv(text)
        self.assertEqual(_col(report, "i")["type"], "int")
        self.assertEqual(_col(report, "f")["type"], "float")
        self.assertEqual(_col(report, "b")["type"], "bool")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(_col(report, "s")["type"], "string")

    def test_int_counts_as_float_once_column_has_float(self) -> None:
        report = profile_csv("n\n1\n2.5\n3\n")
        column = _col(report, "n")
        self.assertEqual(column["type"], "float")
        self.assertEqual(report["issues"]["type_drift"], [])
        self.assertEqual(column["min"], 1.0)
        self.assertEqual(column["max"], 3.0)

    def test_null_rate_distinct_and_bounds(self) -> None:
        text = "v\n3\n\n1\n3\n  \n"
        report = profile_csv(text)
        column = _col(report, "v")
        # The truly blank line is skipped; the whitespace-only line is a null row.
        self.assertEqual(report["well_formed_row_count"], 4)
        self.assertEqual(column["null_count"], 1)
        self.assertEqual(column["null_rate"], 0.25)
        self.assertEqual(column["distinct_count"], 2)
        self.assertEqual((column["min"], column["max"]), (1, 3))

    def test_drift_example_reports_exact_line(self) -> None:
        report = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual(
            report["issues"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": "n",
                    "value": "x",
                    "expected_type": "int",
                    "actual_type": "string",
                }
            ],
        )

    def test_drift_on_float_column_is_not_int(self) -> None:
        report = profile_csv("n\n1.5\nx\n2\n")
        self.assertEqual(_col(report, "n")["type"], "float")
        drift = report["issues"]["type_drift"]
        self.assertEqual([(d["line"], d["value"]) for d in drift], [(3, "x")])

    def test_tie_breaks_by_fixed_type_order(self) -> None:
        report = profile_csv("n\n1\nx\n")
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual([d["line"] for d in report["issues"]["type_drift"]], [3])

    def test_drift_sorted_by_line_then_column(self) -> None:
        report = profile_csv("a,b\n1,x\nx,2\n2,y\n")
        drift = [(d["line"], d["column"]) for d in report["issues"]["type_drift"]]
        self.assertEqual(drift, [(3, "a"), (3, "b")])

    def test_drift_ordered_by_line_across_lines(self) -> None:
        report = profile_csv("a,b\n1,1\n2,x\nx,2\n")
        drift = [(d["line"], d["column"]) for d in report["issues"]["type_drift"]]
        self.assertEqual(drift, [(3, "b"), (4, "a")])

    def test_bool_column_has_no_bounds(self) -> None:
        column = _col(profile_csv("b\ntrue\nFalse\n"), "b")
        self.assertEqual(column["type"], "bool")
        self.assertIsNone(column["min"])
        self.assertIsNone(column["max"])


class RaggedRowTests(unittest.TestCase):
    def test_ragged_rows_reported_with_line_and_excluded(self) -> None:
        text = "a,b\n1,2\n3\n4,5,6\n7,8\n"
        report = profile_csv(text)
        self.assertEqual(
            report["issues"]["ragged_rows"],
            [
                {"line": 3, "expected_fields": 2, "actual_fields": 1},
                {"line": 4, "expected_fields": 2, "actual_fields": 3},
            ],
        )
        self.assertEqual(report["well_formed_row_count"], 2)
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(_col(report, "a")["null_count"], 0)

    def test_line_numbers_account_for_quoted_multiline_fields(self) -> None:
        text = 'a,b\n"line one\nline two",1\n2\n'
        report = profile_csv(text)
        self.assertEqual(report["issues"]["ragged_rows"][0]["line"], 4)

    def test_blank_lines_are_not_ragged(self) -> None:
        report = profile_csv("a,b\n\n1,2\n\n")
        self.assertEqual(report["issues"]["ragged_rows"], [])
        self.assertEqual(report["row_count"], 1)


class DuplicateHeaderTests(unittest.TestCase):
    def test_duplicate_names_reported_with_positions(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["issues"]["duplicate_headers"],
            [{"name": "id", "columns": [1, 3]}],
        )
        self.assertEqual(report["header"], ["id", "name", "id"])

    def test_duplicate_names_with_whitespace_are_detected(self) -> None:
        report = profile_csv("id, id\n1,2\n")
        self.assertEqual(report["issues"]["duplicate_headers"][0]["columns"], [1, 2])

    def test_no_duplicates_yields_empty_list(self) -> None:
        self.assertEqual(profile_csv("a,b\n1,2\n")["issues"]["duplicate_headers"], [])

    def test_drift_on_duplicate_named_columns_uses_positions(self) -> None:
        report = profile_csv("a,a\n1,2\nx,3\n")
        drift = [(d["line"], d["value"]) for d in report["issues"]["type_drift"]]
        self.assertEqual(drift, [(3, "x")])
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])


class HighNullTests(unittest.TestCase):
    def test_columns_at_or_above_threshold_are_listed(self) -> None:
        report = profile_csv("a,b,c\n,1,\n,2,x\n,,\n")
        self.assertEqual(
            report["issues"]["high_null_columns"],
            {"threshold": 0.5, "columns": ["a", "c"]},
        )

    def test_custom_threshold(self) -> None:
        report = profile_csv("a,b\n,1\n2,\n", null_threshold=0.9)
        self.assertEqual(report["issues"]["high_null_columns"]["columns"], [])

    def test_invalid_threshold_rejected(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)


class EmptyInputTests(unittest.TestCase):
    def test_empty_string(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["header"], [])
        self.assertIsNone(report["header_line"])
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["issues"]["type_drift"], [])

    def test_blank_lines_only(self) -> None:
        report = profile_csv("\n\n\n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only_columns_have_zero_rows(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["issues"]["high_null_columns"]["columns"], [])

    def test_all_null_column(self) -> None:
        column = _col(profile_csv("a,b\n,1\n,2\n"), "a")
        self.assertEqual(column["null_rate"], 1.0)
        self.assertEqual(column["distinct_count"], 0)
        self.assertIsNone(column["min"])

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(None)  # type: ignore[arg-type]


class IsoDateTests(unittest.TestCase):
    def test_valid_dates_form_iso_date_column_with_bounds(self) -> None:
        column = _col(profile_csv("d\n2024-02-29\n2023-01-15\n"), "d")
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-01-15", "2024-02-29"))

    def test_impossible_calendar_date_is_string(self) -> None:
        report = profile_csv("d\n2023-02-30\n2023-01-01\n2023-01-02\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        drift = report["issues"]["type_drift"]
        self.assertEqual([(d["line"], d["actual_type"]) for d in drift], [(2, "string")])

    def test_non_iso_date_formats_are_not_dates(self) -> None:
        report = profile_csv("d\n01/02/2024\n01/03/2024\n2024-1-2\n")
        self.assertEqual(_col(report, "d")["type"], "string")
        self.assertEqual(report["issues"]["type_drift"], [])


class DeterminismTests(unittest.TestCase):
    TEXT = "id,name,score,when\n1,a,1.5,2024-01-01\n2,,x,2024-01-02\n3,c\n"

    def test_report_is_json_serializable_and_stable(self) -> None:
        first = profile_csv(self.TEXT)
        second = profile_csv(self.TEXT)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))

    def test_columns_follow_header_order(self) -> None:
        report = profile_csv(self.TEXT)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "score", "when"])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
