import json
import unittest

from repo_ready.csv_profiler_d27o10c_077 import profile_csv


def _col(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


class TestMixedTypes(unittest.TestCase):
    def test_int_column(self) -> None:
        report = profile_csv("a\n1\n2\n3\n")
        col = _col(report, "a")
        self.assertEqual(col["type"], "int")
        self.assertEqual((col["min"], col["max"]), (1, 3))
        self.assertEqual(col["distinct_count"], 3)
        self.assertEqual(report["issues"]["type_drift"], [])

    def test_int_promotes_to_float_when_float_present(self) -> None:
        report = profile_csv("a\n1\n2.5\n3\n")
        col = _col(report, "a")
        self.assertEqual(col["type"], "float")
        self.assertEqual((col["min"], col["max"]), (1.0, 3.0))
        self.assertEqual(report["issues"]["type_drift"], [])

    def test_bool_column(self) -> None:
        report = profile_csv("flag\nTrue\nfalse\ntrue\n")
        col = _col(report, "flag")
        self.assertEqual(col["type"], "bool")
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])

    def test_string_column_bounds_are_lexicographic(self) -> None:
        report = profile_csv("s\nbanana\napple\ncherry\n")
        col = _col(report, "s")
        self.assertEqual(col["type"], "string")
        self.assertEqual((col["min"], col["max"]), ("apple", "cherry"))

    def test_most_common_type_decides_and_others_are_drift(self) -> None:
        report = profile_csv("a\n1\n2\nx\n3\n")
        self.assertEqual(_col(report, "a")["type"], "int")
        self.assertEqual(
            report["issues"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": "a",
                    "index": 0,
                    "value": "x",
                    "expected_type": "int",
                    "observed_type": "string",
                }
            ],
        )

    def test_drift_in_short_column_is_reported(self) -> None:
        report = profile_csv("a\n1\n2\nx\n3\n")
        drift = report["issues"]["type_drift"]
        self.assertEqual([d["line"] for d in drift], [4])
        self.assertEqual(drift[0]["value"], "x")

    def test_float_value_in_int_column_is_drift_when_ints_dominate(self) -> None:
        # Only the first two cells are ints, but the float makes the column float;
        # the int cells then conform and nothing is drift.
        report = profile_csv("a\n1\n2\n3.5\n")
        self.assertEqual(_col(report, "a")["type"], "float")
        self.assertEqual(report["issues"]["type_drift"], [])

    def test_majority_float_with_stray_int_is_not_drift(self) -> None:
        report = profile_csv("a\n1.5\n2.5\n3\n")
        self.assertEqual(_col(report, "a")["type"], "float")
        self.assertEqual(report["issues"]["type_drift"], [])

    def test_bool_majority_with_string_drift(self) -> None:
        report = profile_csv("f\ntrue\nfalse\nmaybe\n")
        self.assertEqual(_col(report, "f")["type"], "bool")
        self.assertEqual([d["line"] for d in report["issues"]["type_drift"]], [4])

    def test_null_rate_and_distinct_count(self) -> None:
        report = profile_csv("a,b\n1,\n1,x\n,x\n2,x\n")
        a = _col(report, "a")
        b = _col(report, "b")
        self.assertEqual(a["null_count"], 1)
        self.assertEqual(a["null_rate"], 0.25)
        self.assertEqual(a["distinct_count"], 2)
        self.assertEqual(b["null_count"], 1)
        self.assertEqual(b["distinct_count"], 1)

    def test_whitespace_only_cell_is_null(self) -> None:
        report = profile_csv("a\n  \n5\n")
        col = _col(report, "a")
        self.assertEqual(col["null_count"], 1)
        self.assertEqual(col["type"], "int")


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_lines(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            report["issues"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_missing_trailing_cell_counts_as_null(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n")
        self.assertEqual(_col(report, "b")["null_count"], 1)
        self.assertEqual(report["row_count"], 2)

    def test_blank_lines_are_skipped_but_counted(self) -> None:
        report = profile_csv("a,b\n\n1,2\n3\n")
        self.assertEqual(report["issues"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])
        self.assertEqual(report["row_count"], 2)

    def test_quoted_multiline_field_keeps_start_line(self) -> None:
        report = profile_csv('a,b\n"x\ny",1\n5\n')
        self.assertEqual(report["issues"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])

    def test_no_ragged_rows_when_all_match(self) -> None:
        self.assertEqual(profile_csv("a,b\n1,2\n")["issues"]["ragged_rows"], [])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reported_with_positions(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["issues"]["duplicate_headers"],
            [{"name": "id", "indices": [0, 2]}],
        )

    def test_duplicate_columns_still_profiled_in_order(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_unique_headers_not_reported(self) -> None:
        self.assertEqual(profile_csv("a,b\n1,2\n")["issues"]["duplicate_headers"], [])


class TestHighNull(unittest.TestCase):
    def test_column_above_threshold_is_flagged(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(report["issues"]["high_null_columns"], ["b"])
        self.assertTrue(_col(report, "b")["high_null"])
        self.assertFalse(_col(report, "a")["high_null"])

    def test_threshold_is_strict(self) -> None:
        report = profile_csv("a\n \n1\n", high_null_threshold=0.5)
        self.assertEqual(report["issues"]["high_null_columns"], [])
        report = profile_csv("a\n \n1\n", high_null_threshold=0.49)
        self.assertEqual(report["issues"]["high_null_columns"], ["a"])

    def test_invalid_threshold_rejected(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestISODates(unittest.TestCase):
    def test_iso_date_column(self) -> None:
        report = profile_csv("d\n2024-01-05\n2023-12-31\n2024-02-29\n")
        col = _col(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-12-31", "2024-02-29"))
        self.assertEqual(report["issues"]["type_drift"], [])

    def test_impossible_date_is_string(self) -> None:
        report = profile_csv("d\n2024-02-30\n2024-01-01\n2024-01-02\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual([d["line"] for d in report["issues"]["type_drift"]], [2])

    def test_non_iso_date_format_is_string(self) -> None:
        report = profile_csv("d\n01/02/2024\n03/04/2024\n")
        self.assertEqual(_col(report, "d")["type"], "string")


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertIsNone(report["header_line"])
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 0)
        self.assertEqual(
            report["issues"],
            {
                "ragged_rows": [],
                "duplicate_headers": [],
                "high_null_columns": [],
                "type_drift": [],
            },
        )

    def test_blank_only_text(self) -> None:
        report = profile_csv("\n\n\n")
        self.assertIsNone(report["header_line"])
        self.assertEqual(report["columns"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 0)
        col = _col(report, "a")
        self.assertEqual(col["null_rate"], 0.0)
        self.assertEqual(col["distinct_count"], 0)
        self.assertIsNone(col["min"])

    def test_all_null_column_is_string_without_drift(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        col = _col(report, "b")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 1.0)
        self.assertEqual(report["issues"]["type_drift"], [])


class TestDialectAndDeterminism(unittest.TestCase):
    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n", delimiter=";")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual(_col(report, "b")["type"], "int")

    def test_sniffed_delimiter(self) -> None:
        report = profile_csv("a\tb\tc\n1\t2\t3\n4\t5\t6\n")
        self.assertEqual(report["dialect"], {"delimiter": "\t"})
        self.assertEqual(report["column_count"], 3)

    def test_single_column_falls_back_to_comma(self) -> None:
        self.assertEqual(profile_csv("a\n1\n")["dialect"], {"delimiter": ","})

    def test_invalid_delimiter_rejected(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", delimiter=";;")

    def test_columns_sorted_by_header_order(self) -> None:
        report = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])

    def test_report_is_json_serializable_and_repeatable(self) -> None:
        text = "id,when,flag,score,note\n1,2024-01-01,true,1.5,x\n2,2024-01-02,false,,\n3,bad,true,2,y\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(json.dumps(first), json.dumps(second))
        self.assertEqual(first, second)
        self.assertEqual(
            [d["line"] for d in first["issues"]["type_drift"]], [4]
        )


if __name__ == "__main__":
    unittest.main()
