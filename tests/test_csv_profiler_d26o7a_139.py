import json
import unittest

from repo_ready.csv_profiler_d26o7a_139 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class TestInferredTypes(unittest.TestCase):
    def test_int_column(self) -> None:
        col = column(profile_csv("n\n1\n-2\n+3\n"), "n")
        self.assertEqual(col["type"], "int")
        self.assertEqual((col["min"], col["max"]), (-2, 3))

    def test_float_column_absorbs_int_cells(self) -> None:
        report = profile_csv("x\n1\n2.5\n3\n")
        col = column(report, "x")
        self.assertEqual(col["type"], "float")
        self.assertEqual((col["min"], col["max"]), (1.0, 3.0))
        self.assertEqual(col["drift_lines"], [])
        self.assertEqual(report["type_drift"], [])

    def test_bool_column_has_no_bounds(self) -> None:
        col = column(profile_csv("flag\nTrue\nfalse\n"), "flag")
        self.assertEqual(col["type"], "bool")
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])

    def test_string_column(self) -> None:
        col = column(profile_csv("name\nbob\nalice\n"), "name")
        self.assertEqual(col["type"], "string")
        self.assertEqual((col["min"], col["max"]), ("alice", "bob"))

    def test_nonfinite_float_text_is_string(self) -> None:
        col = column(profile_csv("v\nnan\ninf\n1e999\n"), "v")
        self.assertEqual(col["type"], "string")

    def test_mixed_types_dominant_wins_and_others_are_drift(self) -> None:
        report = profile_csv("a\n1\n2\nx\n3\n")
        col = column(report, "a")
        self.assertEqual(col["type"], "int")
        self.assertEqual(col["drift_lines"], [4])
        self.assertEqual(
            report["type_drift"],
            [
                {
                    "line": 4,
                    "column": "a",
                    "value": "x",
                    "expected_type": "int",
                    "actual_type": "string",
                }
            ],
        )

    def test_short_column_drift_is_reported(self) -> None:
        report = profile_csv("a\n1\n2\nx\n3\n")
        self.assertEqual([d["line"] for d in report["type_drift"]], [4])

    def test_tie_breaks_by_fixed_order(self) -> None:
        self.assertEqual(column(profile_csv("a\n1\nx\n"), "a")["type"], "int")
        self.assertEqual(column(profile_csv("a\ntrue\nx\n"), "a")["type"], "bool")

    def test_int_drift_inside_float_column_is_not_drift_when_float_dominates(self) -> None:
        report = profile_csv("a\n1.5\n2.5\n3\n")
        self.assertEqual(column(report, "a")["type"], "float")
        self.assertEqual(report["type_drift"], [])


class TestNullsDistinctAndBounds(unittest.TestCase):
    def test_null_rate_and_distinct(self) -> None:
        col = column(profile_csv("a\n1\n \n1\n 2 \n"), "a")
        self.assertEqual(col["rows"], 4)
        self.assertEqual(col["nulls"], 1)
        self.assertEqual(col["non_null"], 3)
        self.assertEqual(col["null_rate"], 0.25)
        self.assertEqual(col["distinct"], 2)
        self.assertEqual((col["min"], col["max"]), (1, 2))

    def test_high_null_columns_use_threshold(self) -> None:
        text = "a,b\n1,\n2,\n3,9\n"
        report = profile_csv(text)
        self.assertEqual([c["name"] for c in report["high_null_columns"]], ["b"])
        report = profile_csv(text, high_null_threshold=0.7)
        self.assertEqual(report["high_null_columns"], [])

    def test_invalid_threshold_rejected(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_reported_with_physical_lines(self) -> None:
        report = profile_csv('a,b\n1,2\n3\n4,5,6\n"multi\nline",7\n')
        self.assertEqual(
            report["ragged_rows"],
            [
                {"line": 3, "expected": 2, "actual": 1},
                {"line": 4, "expected": 2, "actual": 3},
            ],
        )

    def test_short_row_cell_counts_as_null(self) -> None:
        col = column(profile_csv("a,b\n1,2\n3\n"), "b")
        self.assertEqual(col["nulls"], 1)

    def test_blank_lines_are_skipped_but_counted_in_line_numbers(self) -> None:
        report = profile_csv("a,b\n\n1,2\n3\n")
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_headers_reported_with_positions(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["duplicate_headers"],
            [{"name": "id", "columns": [1, 3], "line": 1}],
        )

    def test_duplicate_headers_profiled_by_position_in_order(self) -> None:
        report = profile_csv("x,x\n1,a\n2,b\n")
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2])
        self.assertEqual([c["name"] for c in report["columns"]], ["x", "x"])
        self.assertEqual(report["columns"][1]["type"], "string")

    def test_no_duplicates_reports_empty(self) -> None:
        self.assertEqual(profile_csv("a,b\n1,2\n")["duplicate_headers"], [])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["header"], [])
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["high_null_columns"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 2)
        col = column(report, "a")
        self.assertEqual(col["null_rate"], 0.0)
        self.assertEqual(col["distinct"], 0)
        self.assertIsNone(col["min"])
        self.assertEqual(report["high_null_columns"], [])

    def test_all_blank_text(self) -> None:
        report = profile_csv("\n\n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_all_null_column(self) -> None:
        col = column(profile_csv("a,b\n1,\n2,\n"), "b")
        self.assertEqual(col["null_rate"], 1.0)
        self.assertEqual(col["distinct"], 0)
        self.assertIsNone(col["min"])

    def test_non_string_input_rejected(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(None)  # type: ignore[arg-type]


class TestIsoDates(unittest.TestCase):
    def test_iso_date_column(self) -> None:
        col = column(profile_csv("d\n2024-02-29\n2023-12-31\n"), "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-12-31", "2024-02-29"))

    def test_invalid_calendar_date_is_string(self) -> None:
        col = column(profile_csv("d\n2023-02-29\nx\n2023-02-28\n"), "d")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["drift_lines"], [4])

    def test_date_drift_in_int_column(self) -> None:
        report = profile_csv("d\n1\n2\n2024-01-01\n")
        self.assertEqual(column(report, "d")["type"], "int")
        self.assertEqual(column(report, "d")["drift_lines"], [4])

    def test_non_iso_date_format_is_string(self) -> None:
        self.assertEqual(column(profile_csv("d\n01/02/2024\n"), "d")["type"], "string")


class TestDialectAndDeterminism(unittest.TestCase):
    def test_sniffs_semicolon(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["dialect"]["source"], "sniffed")

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report["dialect"]["source"], "explicit")
        self.assertEqual(report["header"], ["a", "b"])

    def test_invalid_delimiter_rejected(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", delimiter=", ")

    def test_columns_in_header_order(self) -> None:
        report = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3])

    def test_report_is_json_serializable_and_stable(self) -> None:
        text = "id,when,ok\n1,2024-01-01,true\n2,,false\n3,2024-01-03\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(
            json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True)
        )


if __name__ == "__main__":
    unittest.main()
