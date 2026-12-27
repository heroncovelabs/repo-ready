import json
import unittest

from repo_ready.csv_profiler_d27n2_101 import TYPE_NAMES, profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class TestMixedTypes(unittest.TestCase):
    def test_column_types_are_inferred(self):
        text = (
            "i,f,b,d,s\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2.5,False,2024-03-04,beta\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [_col(report, n)["type"] for n in "ifbds"],
            ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual(set(TYPE_NAMES), {"int", "float", "bool", "iso_date", "string"})
        self.assertEqual(report["findings"]["type_drift"], [])

    def test_int_cells_count_as_float_once_column_holds_float(self):
        text = "x\n1\n2.5\n3\n"
        report = profile_csv(text)
        col = _col(report, "x")
        self.assertEqual(col["type"], "float")
        self.assertEqual(report["findings"]["type_drift"], [])
        self.assertEqual(col["min"], 1.0)
        self.assertEqual(col["max"], 3.0)

    def test_int_column_without_float_stays_int(self):
        report = profile_csv("x\n1\n2\n")
        self.assertEqual(_col(report, "x")["type"], "int")

    def test_majority_type_decides_and_minority_cell_is_drift(self):
        # "x" is the only non-int cell, so it is drift on its own line.
        report = profile_csv("n\n1\n2\nx\n3\n")
        col = _col(report, "n")
        self.assertEqual(col["type"], "int")
        self.assertEqual(
            report["findings"]["type_drift"],
            [
                {
                    "line": 4,
                    "index": 0,
                    "column": "n",
                    "value": "x",
                    "expected_type": "int",
                    "found_type": "string",
                }
            ],
        )
        self.assertEqual(col["drift_count"], 1)
        self.assertEqual(col["min"], 1)
        self.assertEqual(col["max"], 3)

    def test_drift_reported_in_short_column(self):
        report = profile_csv("v\n1\n2\nx\n3\n")
        drift = report["findings"]["type_drift"]
        self.assertEqual([d["line"] for d in drift], [4])
        self.assertEqual(drift[0]["value"], "x")

    def test_drift_lines_are_sorted_by_line_then_column(self):
        report = profile_csv("a,b\n1,x\n2,3\nq,4\n")
        drift = report["findings"]["type_drift"]
        self.assertEqual([(d["line"], d["column"]) for d in drift], [(2, "b"), (4, "a")])

    def test_tie_goes_to_more_general_type(self):
        report = profile_csv("c\n1\nx\n")
        col = _col(report, "c")
        self.assertEqual(col["type"], "string")
        self.assertEqual([d["line"] for d in report["findings"]["type_drift"]], [2])

    def test_null_rate_distinct_count_and_bounds(self):
        report = profile_csv("s,n\nb,3\n,\na,9\nb,\n")
        s = _col(report, "s")
        n = _col(report, "n")
        self.assertEqual(s["null_count"], 1)
        self.assertEqual(s["null_rate"], 0.25)
        self.assertEqual(s["distinct_count"], 2)
        self.assertEqual((s["min"], s["max"]), ("a", "b"))
        self.assertEqual(n["null_count"], 2)
        self.assertEqual(n["null_rate"], 0.5)
        self.assertEqual((n["min"], n["max"]), (3, 9))

    def test_whitespace_is_stripped_before_typing(self):
        report = profile_csv("x\n 1 \n  \n2\n")
        col = _col(report, "x")
        self.assertEqual(col["type"], "int")
        self.assertEqual(col["null_count"], 1)
        self.assertEqual(col["max"], 2)


class TestIsoDates(unittest.TestCase):
    def test_valid_iso_dates_are_iso_date(self):
        report = profile_csv("d\n2024-02-29\n1999-12-31\n")
        col = _col(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("1999-12-31", "2024-02-29"))

    def test_impossible_date_is_string(self):
        report = profile_csv("d\n2024-02-30\n2024-01-01\n2024-01-02\n")
        col = _col(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual([d["line"] for d in report["findings"]["type_drift"]], [2])

    def test_other_date_formats_are_not_iso_date(self):
        report = profile_csv("d\n01/02/2024\n01/03/2024\n2024-01-02T10:00:00\n")
        self.assertEqual(_col(report, "d")["type"], "string")

    def test_bool_and_int_are_not_dates(self):
        report = profile_csv("v\n20240102\n20240103\n")
        self.assertEqual(_col(report, "v")["type"], "int")


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_lines(self):
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["findings"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_missing_cells_of_short_row_are_empty(self):
        text = "a,b,c\n1,2,3\n4,5\n"
        report = profile_csv(text)
        self.assertEqual(_col(report, "c")["null_count"], 1)
        self.assertEqual(_col(report, "a")["null_count"], 0)

    def test_line_numbers_skip_blank_lines_but_count_them(self):
        text = "a,b\n\n1,2\n3\n"
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["findings"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])

    def test_multiline_record_reported_at_its_first_line(self):
        text = 'a,b\n"x\ny",2\n1\n'
        report = profile_csv(text)
        self.assertEqual(report["findings"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])


class TestEmptyCellsAndHighNull(unittest.TestCase):
    def test_high_null_column_lists_header_and_all_empty_cell_lines(self):
        text = "a,b\n,1\n2,\n,\n3,4\n"
        report = profile_csv(text)
        findings = report["findings"]["high_null_columns"]
        by_col = {f["column"]: f for f in findings}
        self.assertIn("a", by_col)
        self.assertEqual(by_col["a"]["header_line"], 1)
        self.assertEqual(by_col["a"]["empty_cell_lines"], [2, 4])
        self.assertEqual(by_col["b"]["empty_cell_lines"], [3, 4])
        self.assertEqual(by_col["b"]["header_line"], 1)

    def test_empty_cells_of_too_short_rows_are_included(self):
        text = "a,b,c\n1,2,3\n4\n5,6\n7,8,9\n"
        report = profile_csv(text, high_null_threshold=0.25)
        by_col = {f["column"]: f for f in report["findings"]["high_null_columns"]}
        self.assertEqual(by_col["b"]["empty_cell_lines"], [3])
        self.assertEqual(by_col["c"]["empty_cell_lines"], [3, 4])
        self.assertEqual(by_col["c"]["header_line"], 1)
        self.assertNotIn("a", by_col)

    def test_threshold_controls_high_null(self):
        text = "a,b\n,1\n2,3\n3,4\n"
        self.assertEqual(profile_csv(text)["findings"]["high_null_columns"], [])
        flagged = profile_csv(text, high_null_threshold=0.3)["findings"]["high_null_columns"]
        self.assertEqual([f["column"] for f in flagged], ["a"])
        self.assertEqual(flagged[0]["empty_cell_lines"], [2])

    def test_column_without_empty_cells_is_never_high_null(self):
        report = profile_csv("a\n1\n2\n", high_null_threshold=0.0)
        self.assertEqual(report["findings"]["high_null_columns"], [])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_names_reported_with_indices_and_line(self):
        text = "id,name,id\n1,a,2\n"
        report = profile_csv(text)
        self.assertEqual(
            report["findings"]["duplicate_headers"],
            [{"name": "id", "indices": [0, 2], "header_line": 1}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])

    def test_duplicate_header_line_follows_leading_blank_lines(self):
        report = profile_csv("\nx,x\n1,2\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(report["findings"]["duplicate_headers"][0]["header_line"], 2)

    def test_unique_headers_have_no_findings(self):
        self.assertEqual(profile_csv("a,b\n1,2\n")["findings"]["duplicate_headers"], [])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertIsNone(report["header_line"])
        self.assertEqual(report["header"], [])
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            report["findings"],
            {"ragged_rows": [], "duplicate_headers": [], "high_null_columns": [], "type_drift": []},
        )

    def test_only_blank_lines(self):
        report = profile_csv("\n\n\n")
        self.assertIsNone(report["header_line"])
        self.assertEqual(report["columns"], [])

    def test_header_only_has_zero_rows_and_string_columns(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 0)
        col = _col(report, "a")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 0.0)
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])

    def test_all_empty_column_is_string_with_full_null_rate(self):
        report = profile_csv("a,b\n1,\n2,\n")
        col = _col(report, "b")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 1.0)
        self.assertEqual(col["distinct_count"], 0)

    def test_invalid_arguments_raise(self):
        with self.assertRaises(TypeError):
            profile_csv(b"a\n")
        with self.assertRaises(ValueError):
            profile_csv("a\n", delimiter="::")
        with self.assertRaises(ValueError):
            profile_csv("a\n", high_null_threshold=1.5)


class TestDeterminismAndSerialization(unittest.TestCase):
    TEXT = "z,a,m\n1,x,2024-01-01\n,y,\n3.5,,2024-01-02\nq,z,2024-01-02\n"

    def test_columns_follow_header_order(self):
        report = profile_csv(self.TEXT)
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_report_is_json_serializable_and_stable(self):
        first = json.dumps(profile_csv(self.TEXT), sort_keys=True)
        second = json.dumps(profile_csv(self.TEXT), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first)["row_count"], 4)

    def test_delimiter_is_used_and_reported(self):
        report = profile_csv("a;b\n1;2\n", delimiter=";")
        self.assertEqual(report["delimiter"], ";")
        self.assertEqual(report["header"], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
