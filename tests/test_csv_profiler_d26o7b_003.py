import json
import unittest

from repo_ready.csv_profiler_d26o7b_003 import (
    detect_delimiter,
    infer_cell_type,
    profile_csv,
)


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestInferCellType(unittest.TestCase):
    def test_scalar_types(self):
        self.assertEqual(infer_cell_type("42"), "int")
        self.assertEqual(infer_cell_type("-7"), "int")
        self.assertEqual(infer_cell_type("3.5"), "float")
        self.assertEqual(infer_cell_type("1e3"), "float")
        self.assertEqual(infer_cell_type("TRUE"), "bool")
        self.assertEqual(infer_cell_type("2024-02-29"), "iso_date")
        self.assertEqual(infer_cell_type("hello"), "string")
        self.assertIsNone(infer_cell_type("   "))

    def test_invalid_iso_date_is_string(self):
        self.assertEqual(infer_cell_type("2024-13-01"), "string")
        self.assertEqual(infer_cell_type("2023-02-29"), "string")


class TestMixedTypes(unittest.TestCase):
    def test_column_types_and_bounds(self):
        text = "a,b,c,d\n1,1.5,true,x\n2,2,false,y\n,,,\n3,3.25,true,x\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 4)
        a = _col(report, "a")
        self.assertEqual(a["type"], "int")
        self.assertEqual((a["min"], a["max"]), (1, 3))
        self.assertEqual(a["null_count"], 1)
        self.assertEqual(a["null_rate"], 0.25)
        self.assertEqual(a["distinct_count"], 3)
        b = _col(report, "b")
        self.assertEqual(b["type"], "float")
        self.assertEqual((b["min"], b["max"]), (1.5, 3.25))
        self.assertEqual(_col(report, "c")["type"], "bool")
        d = _col(report, "d")
        self.assertEqual(d["type"], "string")
        self.assertEqual((d["min"], d["max"]), ("x", "y"))
        self.assertEqual(report["type_drift"], [])

    def test_int_counts_as_float_once_column_holds_float(self):
        report = profile_csv("v\n1\n2\n2.5\n")
        self.assertEqual(_col(report, "v")["type"], "float")
        self.assertEqual(report["type_drift"], [])

    def test_short_column_drift_reported_with_line(self):
        report = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual(
            report["type_drift"],
            [
                {
                    "line": 4,
                    "column": "n",
                    "column_index": 1,
                    "value": "x",
                    "actual_type": "string",
                    "expected_type": "int",
                }
            ],
        )

    def test_tie_goes_to_first_seen_type(self):
        report = profile_csv("c\nx\n1\n")
        self.assertEqual(_col(report, "c")["type"], "string")
        self.assertEqual([d["line"] for d in report["type_drift"]], [3])

    def test_drift_line_is_physical_line_across_quoted_newline(self):
        text = 'a,b\n"multi\nline",1\nfoo,2\n"bar\nbaz",3\n4,oops\n'
        report = profile_csv(text)
        self.assertEqual(_col(report, "a")["type"], "string")
        self.assertEqual(_col(report, "b")["type"], "int")
        self.assertEqual(
            [(d["line"], d["column"], d["value"]) for d in report["type_drift"]],
            [(7, "a", "4"), (7, "b", "oops")],
        )

    def test_blank_lines_are_skipped_but_counted_for_line_numbers(self):
        report = profile_csv("a\n\n1\n\nx\n")
        self.assertEqual(report["row_count"], 2)
        self.assertEqual([d["line"] for d in report["type_drift"]], [5])


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_lines(self):
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["column_count"], 3)
        self.assertEqual(_col(report, "c")["null_count"], 1)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_names_reported_with_positions(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["duplicate_headers"], [{"name": "id", "indices": [1, 3]}]
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3])

    def test_unique_headers_report_nothing(self):
        self.assertEqual(profile_csv("a,b\n1,2\n")["duplicate_headers"], [])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["ragged_rows"], [])
        self.assertEqual(report["type_drift"], [])
        self.assertEqual(report["high_null_columns"], [])

    def test_header_only(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 2)
        a = _col(report, "a")
        self.assertEqual((a["null_rate"], a["distinct_count"], a["min"], a["max"]), (0.0, 0, None, None))
        self.assertEqual(report["high_null_columns"], [])

    def test_only_blank_lines(self):
        self.assertEqual(profile_csv("\n\n")["row_count"], 0)


class TestIsoDates(unittest.TestCase):
    def test_date_column_bounds_and_type(self):
        report = profile_csv("when,n\n2024-01-05,1\n2023-12-31,2\n,3\n2024-02-29,4\n")
        when = _col(report, "when")
        self.assertEqual(when["type"], "iso_date")
        self.assertEqual((when["min"], when["max"]), ("2023-12-31", "2024-02-29"))
        self.assertEqual(when["null_count"], 1)
        self.assertEqual(when["distinct_count"], 3)
        self.assertEqual(report["type_drift"], [])

    def test_impossible_date_is_drift_in_date_column(self):
        report = profile_csv("when\n2024-01-05\n2024-13-01\n2024-01-06\n")
        self.assertEqual(_col(report, "when")["type"], "iso_date")
        self.assertEqual(
            [(d["line"], d["actual_type"]) for d in report["type_drift"]],
            [(3, "string")],
        )


class TestAnomalies(unittest.TestCase):
    def test_high_null_columns_use_strict_threshold(self):
        text = "a,b,c\n1,,\n2,,x\n3,,\n4,5,\n"
        report = profile_csv(text)
        self.assertEqual(report["high_null_columns"], ["b", "c"])
        self.assertTrue(_col(report, "b")["high_null"])
        self.assertFalse(_col(report, "a")["high_null"])
        # b and c are 3/4 null: flagged at 0.5 and 0.74, but not at 0.75 (strict).
        self.assertEqual(profile_csv(text, high_null_threshold=0.74)["high_null_columns"], ["b", "c"])
        self.assertEqual(profile_csv(text, high_null_threshold=0.75)["high_null_columns"], [])

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestDialectAndDeterminism(unittest.TestCase):
    def test_delimiter_detection(self):
        self.assertEqual(detect_delimiter("a;b;c\n1;2;3\n"), ";")
        self.assertEqual(detect_delimiter("a\tb\n"), "\t")
        self.assertEqual(detect_delimiter("solo\n"), ",")

    def test_explicit_delimiter_used(self):
        report = profile_csv("a|b\n1|x\n", delimiter="|")
        self.assertEqual(report["dialect"], {"delimiter": "|", "quotechar": '"'})
        self.assertEqual(_col(report, "a")["type"], "int")

    def test_report_is_json_serializable_and_repeatable(self):
        text = "a,b\n1,x\n2\n1,y,z\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual([c["name"] for c in json.loads(first)["columns"]], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
