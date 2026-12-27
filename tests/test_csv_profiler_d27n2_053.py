import json
import unittest

from repo_ready.csv_profiler_d27n2_053 import profile_csv


def col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestMixedTypes(unittest.TestCase):
    def setUp(self) -> None:
        self.text = (
            "id,price,active,signed,label\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2,false,2024-03-04,beta\n"
            "3,3,true,2023-12-31,gamma\n"
        )
        self.report = profile_csv(self.text)

    def test_int_column(self) -> None:
        c = col(self.report, "id")
        self.assertEqual(c["type"], "int")
        self.assertEqual((c["min"], c["max"]), (1, 3))
        self.assertEqual(c["distinct_count"], 3)

    def test_int_promoted_to_float_when_column_holds_float(self) -> None:
        c = col(self.report, "price")
        self.assertEqual(c["type"], "float")
        self.assertEqual((c["min"], c["max"]), (1.5, 3.0))
        self.assertEqual(self.report["type_drift"], [])

    def test_bool_column(self) -> None:
        c = col(self.report, "active")
        self.assertEqual(c["type"], "bool")
        self.assertIsNone(c["min"])
        self.assertIsNone(c["max"])

    def test_iso_date_column_bounds(self) -> None:
        c = col(self.report, "signed")
        self.assertEqual(c["type"], "iso_date")
        self.assertEqual((c["min"], c["max"]), ("2023-12-31", "2024-03-04"))

    def test_string_column(self) -> None:
        c = col(self.report, "label")
        self.assertEqual(c["type"], "string")
        self.assertEqual((c["min"], c["max"]), ("alpha", "gamma"))

    def test_columns_in_header_order_with_header_line(self) -> None:
        self.assertEqual(
            [c["name"] for c in self.report["columns"]],
            ["id", "price", "active", "signed", "label"],
        )
        self.assertEqual([c["index"] for c in self.report["columns"]], [1, 2, 3, 4, 5])
        self.assertTrue(all(c["header_line"] == 1 for c in self.report["columns"]))
        self.assertEqual(self.report["header_line"], 1)
        self.assertEqual(self.report["row_count"], 3)

    def test_json_serializable_and_deterministic(self) -> None:
        first = json.dumps(profile_csv(self.text), sort_keys=True)
        second = json.dumps(profile_csv(self.text), sort_keys=True)
        self.assertEqual(first, second)


class TestNullsAndEmptyCells(unittest.TestCase):
    def test_empty_cell_lines_reported_for_each_column(self) -> None:
        text = "a,b\n1,\n,x\n3,  \n"
        report = profile_csv(text)
        a, b = report["columns"]
        self.assertEqual(a["empty_lines"], [3])
        self.assertEqual(b["empty_lines"], [2, 4])
        self.assertEqual(b["header_line"], 1)
        self.assertEqual(b["null_count"], 2)
        self.assertAlmostEqual(b["null_rate"], 2 / 3)

    def test_short_row_missing_cells_are_empty(self) -> None:
        text = "a,b,c\n1,2,3\n4\n5,6\n7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(report["ragged_rows"], [
            {"line": 3, "expected": 3, "actual": 1},
            {"line": 4, "expected": 3, "actual": 2},
        ])
        self.assertEqual(col(report, "a")["empty_lines"], [])
        self.assertEqual(col(report, "b")["empty_lines"], [3])
        self.assertEqual(col(report, "c")["empty_lines"], [3, 4])
        self.assertEqual(col(report, "c")["header_line"], 1)

    def test_long_row_extra_cells_ignored_for_columns(self) -> None:
        report = profile_csv("a,b\n1,2,9\n3,4\n")
        self.assertEqual(report["ragged_rows"], [{"line": 2, "expected": 2, "actual": 3}])
        self.assertEqual(col(report, "a")["type"], "int")
        self.assertEqual(col(report, "a")["null_count"], 0)

    def test_high_null_columns(self) -> None:
        text = "a,b,c\n1,,\n2,,x\n3,,\n4,5,\n"
        report = profile_csv(text)
        self.assertEqual(
            [h["name"] for h in report["high_null_columns"]], ["b", "c"]
        )
        self.assertEqual(report["high_null_columns"][0]["null_rate"], 0.75)

    def test_high_null_threshold_is_configurable(self) -> None:
        text = "a,b\n1,\n2,3\n3,4\n4,5\n"
        self.assertEqual(profile_csv(text)["high_null_columns"], [])
        flagged = profile_csv(text, high_null_threshold=0.25)
        self.assertEqual([h["name"] for h in flagged["high_null_columns"]], ["b"])

    def test_null_rate_for_pure_empty_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        self.assertEqual(col(report, "b")["null_rate"], 1.0)
        self.assertEqual(col(report, "b")["type"], "string")
        self.assertEqual(col(report, "b")["distinct_count"], 0)


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_with_exact_lines(self) -> None:
        text = "a,b\n1,2\n3\n4,5,6\n7,8\n"
        report = profile_csv(text)
        self.assertEqual(
            report["ragged_rows"],
            [
                {"line": 3, "expected": 2, "actual": 1},
                {"line": 4, "expected": 2, "actual": 3},
            ],
        )
        self.assertEqual(report["row_count"], 4)

    def test_blank_lines_are_skipped_but_counted_for_line_numbers(self) -> None:
        text = "a,b\n\n1,2\n\n3\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["ragged_rows"], [{"line": 5, "expected": 2, "actual": 1}])

    def test_multiline_quoted_record_reports_start_line(self) -> None:
        text = 'a,b\n"x\ny",2\n3\n'
        report = profile_csv(text)
        self.assertEqual(report["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])
        self.assertEqual(col(report, "b")["distinct_count"], 1)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_headers_reported(self) -> None:
        report = profile_csv("id,name,id,name,other\n1,a,2,b,c\n")
        self.assertEqual(
            report["duplicate_headers"],
            [
                {"name": "id", "line": 1, "positions": [1, 3]},
                {"name": "name", "line": 1, "positions": [2, 4]},
            ],
        )

    def test_duplicate_columns_still_profiled_by_index(self) -> None:
        report = profile_csv("x,x\n1,a\n2,b\n")
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2])
        self.assertEqual(col_by_index(report, 1)["type"], "int")
        self.assertEqual(col_by_index(report, 2)["type"], "string")

    def test_no_duplicates_reports_empty_list(self) -> None:
        self.assertEqual(profile_csv("a,b\n1,2\n")["duplicate_headers"], [])


def col_by_index(report, index):
    return next(c for c in report["columns"] if c["index"] == index)


class TestTypeDrift(unittest.TestCase):
    def test_drift_in_short_column_reported_with_line(self) -> None:
        report = profile_csv("n\n1\n2\nx\n3\n")
        c = col(report, "n")
        self.assertEqual(c["type"], "int")
        self.assertEqual(c["drift_lines"], [4])
        self.assertEqual(
            report["type_drift"],
            [{"line": 4, "column": "n", "index": 1,
              "expected_type": "int", "found_type": "string"}],
        )
        self.assertEqual((c["min"], c["max"]), (1, 3))

    def test_tie_breaks_to_general_type(self) -> None:
        report = profile_csv("n\n1\nx\n")
        self.assertEqual(col(report, "n")["type"], "string")
        self.assertEqual(col(report, "n")["drift_lines"], [2])

    def test_float_column_with_int_cells_has_no_drift(self) -> None:
        report = profile_csv("v\n1\n2.5\n3\n")
        self.assertEqual(col(report, "v")["type"], "float")
        self.assertEqual(report["type_drift"], [])

    def test_date_drift_in_int_column(self) -> None:
        report = profile_csv("v\n1\n2024-01-01\n2\n3\n")
        self.assertEqual(col(report, "v")["drift_lines"], [3])
        self.assertEqual(report["type_drift"][0]["found_type"], "iso_date")

    def test_invalid_date_is_string(self) -> None:
        report = profile_csv("d\n2024-01-01\n2024-02-30\n2024-03-03\n")
        self.assertEqual(col(report, "d")["type"], "iso_date")
        self.assertEqual(col(report, "d")["drift_lines"], [3])

    def test_non_finite_floats_are_strings(self) -> None:
        report = profile_csv("v\n1.0\nnan\n2.0\n")
        self.assertEqual(col(report, "v")["type"], "float")
        self.assertEqual(col(report, "v")["drift_lines"], [3])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertIsNone(report["header_line"])
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["type_drift"], [])
        json.dumps(report)

    def test_only_blank_lines(self) -> None:
        report = profile_csv("\n\n\n")
        self.assertIsNone(report["header_line"])
        self.assertEqual(report["columns"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 0)
        c = col(report, "a")
        self.assertEqual(c["null_rate"], 0.0)
        self.assertEqual(c["type"], "string")
        self.assertIsNone(c["min"])
        self.assertEqual(report["high_null_columns"], [])

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="ab")
        with self.assertRaises(TypeError):
            profile_csv(None)  # type: ignore[arg-type]


class TestDialect(unittest.TestCase):
    def test_semicolon_detected(self) -> None:
        report = profile_csv("a;b;c\n1;2;3\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b", "c"])

    def test_tab_detected(self) -> None:
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")

    def test_default_comma(self) -> None:
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["delimiter"], ",")


if __name__ == "__main__":
    unittest.main()
