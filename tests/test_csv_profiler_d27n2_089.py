import json
import unittest

from repo_ready.csv_profiler_d27n2_089 import (
    classify_value,
    detect_dialect,
    profile_csv,
    to_json,
)


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_types(self):
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-7"), "int")
        self.assertEqual(classify_value("3.5"), "float")
        self.assertEqual(classify_value("1e5"), "float")
        self.assertEqual(classify_value("True"), "bool")
        self.assertEqual(classify_value("false"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("hello"), "string")
        self.assertEqual(classify_value("nan"), "string")


class TestDialect(unittest.TestCase):
    def test_semicolon_detected(self):
        self.assertEqual(detect_dialect("a;b;c\n1;2;3\n"), ";")

    def test_tab_detected(self):
        self.assertEqual(detect_dialect("a\tb\n1\t2\n"), "\t")

    def test_default_comma_for_single_column(self):
        self.assertEqual(detect_dialect("a\n1\n2\n"), ",")

    def test_empty_defaults_to_comma(self):
        self.assertEqual(detect_dialect(""), ",")


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertIsNone(report["header_line"])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["findings"]["ragged_rows"], [])

    def test_blank_lines_only(self):
        report = profile_csv("\n\n\r\n")
        self.assertIsNone(report["header_line"])
        self.assertEqual(report["columns"], [])

    def test_header_only(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        for col in report["columns"]:
            self.assertEqual(col["null_rate"], 0.0)
            self.assertEqual(col["null_count"], 0)
            self.assertEqual(col["type"], "string")
            self.assertIsNone(col["min"])
            self.assertIsNone(col["max"])

    def test_rejects_non_string(self):
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n")

    def test_rejects_bad_threshold(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestMixedTypes(unittest.TestCase):
    TEXT = (
        "i,f,b,d,s\n"
        "1,1.5,true,2024-01-02,apple\n"
        "2,2,false,2024-03-04,banana\n"
        "3,3.25,TRUE,2023-12-31,cherry\n"
    )

    def setUp(self):
        self.report = profile_csv(self.TEXT)

    def test_column_order_and_types(self):
        self.assertEqual([c["name"] for c in self.report["columns"]], ["i", "f", "b", "d", "s"])
        self.assertEqual([c["index"] for c in self.report["columns"]], [0, 1, 2, 3, 4])
        self.assertEqual(
            [c["type"] for c in self.report["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )

    def test_int_bounds(self):
        col = _col(self.report, "i")
        self.assertEqual((col["min"], col["max"]), (1, 3))

    def test_float_bounds_with_int_cell(self):
        col = _col(self.report, "f")
        self.assertEqual((col["min"], col["max"]), (1.5, 3.25))
        self.assertEqual(self.report["findings"]["type_drift_rows"], [])

    def test_bool_bounds(self):
        col = _col(self.report, "b")
        self.assertEqual((col["min"], col["max"]), (False, True))

    def test_string_distinct_and_bounds(self):
        col = _col(self.report, "s")
        self.assertEqual(col["distinct_count"], 3)
        self.assertEqual((col["min"], col["max"]), ("apple", "cherry"))

    def test_float_column_int_cell_not_drift(self):
        drift = [d for d in self.report["findings"]["type_drift_rows"] if d["column"] == "f"]
        self.assertEqual(drift, [])


class TestTypeDrift(unittest.TestCase):
    def test_string_in_int_column_reported_with_line(self):
        report = profile_csv("n\n1\n2\nx\n3\n")
        col = _col(report, "n")
        self.assertEqual(col["type"], "int")
        drift = report["findings"]["type_drift_rows"]
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["value"], "x")
        self.assertEqual(drift[0]["expected_type"], "int")
        self.assertEqual(drift[0]["actual_type"], "string")

    def test_drift_line_accounts_for_blank_lines(self):
        report = profile_csv("n\n\n1\n\n2\nx\n")
        self.assertEqual([d["line"] for d in report["findings"]["type_drift_rows"]], [6])

    def test_majority_decides_type(self):
        report = profile_csv("n\nx\ny\n1\n")
        col = _col(report, "n")
        self.assertEqual(col["type"], "string")
        self.assertEqual([d["line"] for d in report["findings"]["type_drift_rows"]], [4])

    def test_tie_prefers_specific_type(self):
        report = profile_csv("n\n1\nx\n")
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual([d["line"] for d in report["findings"]["type_drift_rows"]], [3])

    def test_drift_sorted_by_line_then_column(self):
        report = profile_csv("a,b\n1,2\nx,y\n3,z\n")
        drift = report["findings"]["type_drift_rows"]
        self.assertEqual([(d["line"], d["column"]) for d in drift], [(2, "b"), (3, "a")])

    def test_short_column_drift_reported(self):
        report = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(len(report["findings"]["type_drift_rows"]), 1)


class TestEmptyCellLines(unittest.TestCase):
    def test_header_and_empty_lines_reported(self):
        report = profile_csv("a,b\n1,\n,2\n3,4\n")
        a = _col(report, "a")
        b = _col(report, "b")
        self.assertEqual(a["header_line"], 1)
        self.assertEqual(a["empty_cell_lines"], [3])
        self.assertEqual(b["empty_cell_lines"], [2])
        self.assertEqual(a["null_count"], 1)
        self.assertEqual(a["null_rate"], round(1 / 3, 6))

    def test_short_row_missing_cells_are_empty(self):
        report = profile_csv("a,b,c\n1,2,3\n4\n5,6\n")
        self.assertEqual(_col(report, "a")["empty_cell_lines"], [])
        self.assertEqual(_col(report, "b")["empty_cell_lines"], [3])
        self.assertEqual(_col(report, "c")["empty_cell_lines"], [3, 4])

    def test_whitespace_cell_is_empty(self):
        report = profile_csv("a\n1\n   \n2\n")
        self.assertEqual(_col(report, "a")["empty_cell_lines"], [3])

    def test_nulls_do_not_count_as_drift(self):
        report = profile_csv("a\n1\n\n2\n")
        self.assertEqual(report["findings"]["type_drift_rows"], [])
        self.assertEqual(_col(report, "a")["type"], "int")

    def test_all_empty_column_is_string_without_bounds(self):
        report = profile_csv("a,b\n1,\n2,\n")
        b = _col(report, "b")
        self.assertEqual(b["type"], "string")
        self.assertEqual(b["empty_cell_lines"], [2, 3])
        self.assertEqual(b["distinct_count"], 0)
        self.assertIsNone(b["min"])


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported(self):
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        ragged = report["findings"]["ragged_rows"]
        self.assertEqual(
            ragged,
            [
                {"line": 3, "expected_fields": 3, "actual_fields": 2},
                {"line": 4, "expected_fields": 3, "actual_fields": 4},
            ],
        )

    def test_ragged_line_with_multiline_quoted_field(self):
        report = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual(
            report["findings"]["ragged_rows"],
            [{"line": 4, "expected_fields": 2, "actual_fields": 1}],
        )

    def test_no_ragged_rows_when_consistent(self):
        report = profile_csv("a,b\n1,2\n3,4\n")
        self.assertEqual(report["findings"]["ragged_rows"], [])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_names_reported_with_header_line(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["findings"]["duplicate_headers"],
            [{"name": "id", "header_line": 1, "indices": [0, 2]}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])

    def test_header_whitespace_counts_as_duplicate(self):
        report = profile_csv("a, a\n1,2\n")
        self.assertEqual(report["findings"]["duplicate_headers"][0]["indices"], [0, 1])

    def test_no_duplicates(self):
        report = profile_csv("a,b\n1,2\n")
        self.assertEqual(report["findings"]["duplicate_headers"], [])

    def test_header_line_after_leading_blank_line(self):
        report = profile_csv("\na,a\n1,2\n")
        self.assertEqual(report["findings"]["duplicate_headers"][0]["header_line"], 2)


class TestHighNullColumns(unittest.TestCase):
    def test_high_null_column_reported_with_lines(self):
        report = profile_csv("a,b\n1,\n2,\n3,9\n")
        high = report["findings"]["high_null_columns"]
        self.assertEqual(len(high), 1)
        self.assertEqual(high[0]["name"], "b")
        self.assertEqual(high[0]["header_line"], 1)
        self.assertEqual(high[0]["empty_cell_lines"], [2, 3])
        self.assertEqual(high[0]["null_rate"], round(2 / 3, 6))

    def test_threshold_is_configurable(self):
        text = "a,b\n1,\n2,\n3,9\n"
        self.assertEqual(profile_csv(text, high_null_threshold=0.9)["findings"]["high_null_columns"], [])
        self.assertEqual(
            [h["name"] for h in profile_csv(text, high_null_threshold=0.6)["findings"]["high_null_columns"]],
            ["b"],
        )

    def test_short_rows_count_toward_high_null(self):
        report = profile_csv("a,b\n1,2\n3\n4\n")
        self.assertEqual([h["name"] for h in report["findings"]["high_null_columns"]], ["b"])
        self.assertEqual(report["findings"]["high_null_columns"][0]["empty_cell_lines"], [3, 4])

    def test_no_high_null_for_complete_columns(self):
        report = profile_csv("a\n1\n2\n")
        self.assertEqual(report["findings"]["high_null_columns"], [])


class TestIsoDates(unittest.TestCase):
    def test_iso_date_column_bounds_chronological(self):
        report = profile_csv("d\n2024-03-01\n2023-12-31\n2024-01-15\n")
        col = _col(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(report["findings"]["type_drift_rows"], [])

    def test_invalid_calendar_date_is_string_drift(self):
        report = profile_csv("d\n2024-01-01\n2024-02-30\n2024-01-02\n")
        drift = report["findings"]["type_drift_rows"]
        self.assertEqual([(d["line"], d["actual_type"]) for d in drift], [(3, "string")])

    def test_non_iso_date_is_drift(self):
        report = profile_csv("d\n2024-01-01\n01/02/2024\n2024-01-03\n")
        self.assertEqual([d["line"] for d in report["findings"]["type_drift_rows"]], [3])


class TestDeterminismAndSerialization(unittest.TestCase):
    TEXT = "a;b;c\n1;x;2024-01-01\n;y;\n2.5;;bad\n3\n"

    def test_json_serializable_and_stable(self):
        first = to_json(profile_csv(self.TEXT))
        second = to_json(profile_csv(self.TEXT))
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first)["delimiter"], ";")

    def test_columns_keep_header_order(self):
        report = profile_csv(self.TEXT)
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b", "c"])

    def test_delimiter_reported(self):
        self.assertEqual(profile_csv(self.TEXT)["delimiter"], ";")

    def test_quoted_delimiter_not_split(self):
        report = profile_csv('a,b\n"x,y",1\n')
        self.assertEqual(_col(report, "a")["distinct_count"], 1)
        self.assertEqual(report["row_count"], 1)


if __name__ == "__main__":
    unittest.main()
