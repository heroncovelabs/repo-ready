import json
import unittest

from repo_ready.csv_profiler_d27o10c_165 import classify_cell, profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class ClassifyCellTests(unittest.TestCase):
    def test_each_type(self):
        self.assertEqual(classify_cell("42"), "int")
        self.assertEqual(classify_cell("-7"), "int")
        self.assertEqual(classify_cell("1.5"), "float")
        self.assertEqual(classify_cell("1e3"), "float")
        self.assertEqual(classify_cell("True"), "bool")
        self.assertEqual(classify_cell("false"), "bool")
        self.assertEqual(classify_cell("2024-02-29"), "iso_date")
        self.assertEqual(classify_cell("hello"), "string")

    def test_impossible_date_and_nan_are_strings(self):
        self.assertEqual(classify_cell("2024-02-30"), "string")
        self.assertEqual(classify_cell("nan"), "string")
        self.assertEqual(classify_cell("inf"), "string")


class MixedTypeTests(unittest.TestCase):
    def test_column_types_and_bounds(self):
        text = "i,f,b,d,s\n1,1.5,true,2024-01-01,apple\n-3,2,false,2023-12-31,pear\n"
        report = profile_csv(text)
        self.assertEqual([c["name"] for c in report["columns"]], ["i", "f", "b", "d", "s"])
        self.assertEqual(_col(report, "i")["type"], "int")
        self.assertEqual((_col(report, "i")["min"], _col(report, "i")["max"]), (-3, 1))
        self.assertEqual(_col(report, "f")["type"], "float")
        self.assertEqual((_col(report, "f")["min"], _col(report, "f")["max"]), (1.5, 2.0))
        self.assertEqual(_col(report, "b")["type"], "bool")
        self.assertIsNone(_col(report, "b")["min"])
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(_col(report, "s")["type"], "string")
        self.assertEqual(report["type_drift"], [])

    def test_int_counts_as_float_once_column_holds_float(self):
        report = profile_csv("x\n1\n2\n3.5\n")
        col = _col(report, "x")
        self.assertEqual(col["type"], "float")
        self.assertEqual(col["drift_count"], 0)
        self.assertEqual(report["type_drift"], [])

    def test_minority_cell_is_drift_with_line_number(self):
        report = profile_csv("a\n1\n2\nx\n3\n")
        self.assertEqual(_col(report, "a")["type"], "int")
        self.assertEqual(
            report["type_drift"],
            [{"line": 4, "column": "a", "index": 0, "value": "x",
              "expected": "int", "actual": "string"}],
        )

    def test_short_column_drift_is_reported(self):
        report = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual([d["line"] for d in report["type_drift"]], [4])

    def test_tie_broken_by_first_seen_type(self):
        report = profile_csv("n\n1.5\nx\n")
        self.assertEqual(_col(report, "n")["type"], "float")
        self.assertEqual([d["line"] for d in report["type_drift"]], [3])

    def test_null_cells_are_excluded_from_typing(self):
        report = profile_csv("n\n5\n  \n6\n")
        col = _col(report, "n")
        self.assertEqual(col["type"], "int")
        self.assertEqual(col["null_count"], 1)
        self.assertEqual(col["null_rate"], 1 / 3)
        self.assertEqual(col["distinct_count"], 2)
        self.assertEqual(report["type_drift"], [])

    def test_all_null_column_is_string_with_no_bounds(self):
        col = _col(profile_csv("a,b\n1,\n2,\n"), "b")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 1.0)
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])


class RaggedRowTests(unittest.TestCase):
    def test_ragged_rows_report_exact_lines(self):
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            report["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_short_row_missing_cell_counts_as_null(self):
        report = profile_csv("a,b\n1,2\n3\n")
        self.assertEqual(_col(report, "b")["null_count"], 1)

    def test_line_number_after_blank_line_and_multiline_field(self):
        text = 'a,b\n\n"x\ny",1\n5\n'
        report = profile_csv(text)
        self.assertEqual(report["ragged_rows"], [{"line": 5, "expected": 2, "actual": 1}])
        self.assertEqual(report["row_count"], 2)

    def test_ragged_rows_do_not_count_as_drift(self):
        report = profile_csv("a,b\n1,2\n3\n")
        self.assertEqual(report["type_drift"], [])


class DuplicateHeaderTests(unittest.TestCase):
    def test_duplicate_names_are_reported(self):
        report = profile_csv("id, name ,id\n1,a,2\n")
        self.assertEqual(
            report["duplicate_headers"], [{"name": "id", "indices": [0, 2]}]
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])

    def test_unique_headers_report_nothing(self):
        self.assertEqual(profile_csv("a,b\n1,2\n")["duplicate_headers"], [])


class EmptyInputTests(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertIsNone(report["header_line"])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["ragged_rows"], [])

    def test_blank_lines_only(self):
        report = profile_csv("\n\n\n")
        self.assertIsNone(report["header_line"])
        self.assertEqual(report["column_count"], 0)

    def test_header_only(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 0)
        col = _col(report, "a")
        self.assertEqual(col["null_rate"], 0.0)
        self.assertEqual(col["type"], "string")
        self.assertEqual(report["high_null_columns"], [])

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class HighNullTests(unittest.TestCase):
    def test_high_null_column_flagged(self):
        report = profile_csv("a,b\n1,\n2,\n3,x\n4,\n")
        self.assertEqual(
            report["high_null_columns"],
            [{"name": "b", "index": 1, "null_rate": 0.75}],
        )

    def test_threshold_is_inclusive(self):
        report = profile_csv("a\n1\n  \n", high_null_threshold=0.5)
        self.assertEqual([h["name"] for h in report["high_null_columns"]], ["a"])


class IsoDateTests(unittest.TestCase):
    def test_valid_dates_have_bounds(self):
        col = _col(profile_csv("d\n2024-03-01\n2023-12-31\n"), "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-12-31", "2024-03-01"))

    def test_invalid_calendar_date_is_drift(self):
        report = profile_csv("d\n2024-01-01\n2024-02-30\n2024-01-02\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(
            [(d["line"], d["actual"]) for d in report["type_drift"]], [(3, "string")]
        )

    def test_date_mixed_with_other_format_is_drift(self):
        report = profile_csv("d\n2024-01-01\n01/02/2024\n2024-01-03\n")
        self.assertEqual([d["line"] for d in report["type_drift"]], [3])


class DeterminismAndDialectTests(unittest.TestCase):
    def test_report_is_json_serializable_and_repeatable(self):
        text = "a,b,a\n1,2024-01-01,x\n2,bad,\n3\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(json.dumps(first)), first)

    def test_custom_delimiter(self):
        report = profile_csv("a;b\n1;2\n", delimiter=";")
        self.assertEqual(report["dialect"], {"delimiter": ";", "quotechar": '"'})
        self.assertEqual(report["column_count"], 2)


if __name__ == "__main__":
    unittest.main()
