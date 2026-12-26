import json
import unittest

from repo_ready.csv_profiler_d26o7b_163 import classify_cell, profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class TestClassifyCell(unittest.TestCase):
    def test_each_class(self) -> None:
        self.assertEqual(classify_cell("42"), ("int", 42))
        self.assertEqual(classify_cell("-7"), ("int", -7))
        self.assertEqual(classify_cell("1.5"), ("float", 1.5))
        self.assertEqual(classify_cell("1e3"), ("float", 1000.0))
        self.assertEqual(classify_cell("TRUE"), ("bool", True))
        self.assertEqual(classify_cell("false"), ("bool", False))
        self.assertEqual(classify_cell("2024-02-29"), ("iso_date", "2024-02-29"))
        self.assertEqual(classify_cell("abc"), ("string", "abc"))

    def test_null_and_invalid_numbers(self) -> None:
        self.assertIsNone(classify_cell("   "))
        self.assertIsNone(classify_cell(""))
        self.assertEqual(classify_cell("nan"), ("string", "nan"))
        self.assertEqual(classify_cell("1e999"), ("string", "1e999"))
        self.assertEqual(classify_cell("1_000"), ("string", "1_000"))


class TestMixedTypes(unittest.TestCase):
    def test_column_types_from_mixed_data(self) -> None:
        text = "i,f,b,d,s\n1,1.5,true,2024-01-01,a\n2,2.5,false,2024-01-02,b\n3,3,true,2024-01-03,c\n"
        report = profile_csv(text)
        self.assertEqual(_col(report, "i")["type"], "int")
        self.assertEqual(_col(report, "f")["type"], "float")
        self.assertEqual(_col(report, "b")["type"], "bool")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(_col(report, "s")["type"], "string")
        self.assertEqual(report["type_drift"], [])

    def test_int_counts_as_float_once_column_holds_float(self) -> None:
        report = profile_csv("v\n1\n2\n2.5\n")
        col = _col(report, "v")
        self.assertEqual(col["type"], "float")
        self.assertEqual(col["drift_count"], 0)
        self.assertEqual(report["type_drift"], [])
        self.assertEqual(col["min"], 1.0)
        self.assertEqual(col["max"], 2.5)

    def test_int_column_without_float_stays_int(self) -> None:
        col = _col(profile_csv("v\n1\n2\n3\n"), "v")
        self.assertEqual(col["type"], "int")
        self.assertEqual((col["min"], col["max"]), (1, 3))

    def test_most_common_type_wins_and_others_are_drift(self) -> None:
        report = profile_csv("v\n1\n2\nx\n3\n")
        self.assertEqual(_col(report, "v")["type"], "int")
        self.assertEqual(
            report["type_drift"],
            [
                {
                    "line": 4,
                    "column": "v",
                    "index": 0,
                    "value": "x",
                    "expected_type": "int",
                    "actual_type": "string",
                }
            ],
        )

    def test_drift_in_short_column_is_reported(self) -> None:
        report = profile_csv("a\n1\n2\nx\n3")
        self.assertEqual([d["line"] for d in report["type_drift"]], [4])
        self.assertEqual(_col(report, "a")["drift_count"], 1)

    def test_no_minimum_share_or_row_count_required(self) -> None:
        # Two cells, one of them drift: still flagged, even though 50% matches.
        report = profile_csv("a\n1\nzz\n")
        self.assertEqual([d["line"] for d in report["type_drift"]], [3])

    def test_tie_breaks_by_fixed_priority(self) -> None:
        report = profile_csv("a\n1\nx\n")
        self.assertEqual(_col(report, "a")["type"], "int")
        self.assertEqual([d["line"] for d in report["type_drift"]], [3])

    def test_drift_detected_across_types(self) -> None:
        report = profile_csv("d\n2024-01-01\n2024-01-02\n2024-01-03\nnot-a-date\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(report["type_drift"][0]["line"], 5)
        self.assertEqual(report["type_drift"][0]["actual_type"], "string")

    def test_drift_on_multiline_record_uses_start_line(self) -> None:
        report = profile_csv('a,b\n"x\ny",1\n,\n2,true\n')
        self.assertEqual(
            [(d["line"], d["column"]) for d in report["type_drift"]],
            [(2, "a"), (2, "b")],
        )


class TestNullsDistinctAndBounds(unittest.TestCase):
    def test_null_rate_and_distinct_count(self) -> None:
        report = profile_csv('a\n1\n""\n1\n2\n')
        col = _col(report, "a")
        self.assertEqual(col["null_count"], 1)
        self.assertEqual(col["null_rate"], 0.25)
        self.assertEqual(col["distinct_count"], 2)
        self.assertEqual((col["min"], col["max"]), (1, 2))

    def test_short_row_counts_missing_cell_as_null(self) -> None:
        report = profile_csv("a,b\n1,x\n2\n")
        col = _col(report, "b")
        self.assertEqual(col["null_count"], 1)
        self.assertEqual(col["null_rate"], 0.5)

    def test_string_bounds_are_lexicographic(self) -> None:
        col = _col(profile_csv("s\nbanana\napple\ncherry\n"), "s")
        self.assertEqual((col["min"], col["max"]), ("apple", "cherry"))

    def test_bool_column_has_no_bounds(self) -> None:
        col = _col(profile_csv("b\ntrue\nfalse\n"), "b")
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])

    def test_drift_does_not_distort_bounds(self) -> None:
        col = _col(profile_csv("v\n5\nx\n7\n"), "v")
        self.assertEqual((col["min"], col["max"]), (5, 7))
        self.assertEqual(col["drift_count"], 1)


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_reported_with_line_numbers(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n4,5,6\n7,8\n")
        self.assertEqual(
            report["ragged_rows"],
            [
                {"line": 3, "expected": 2, "actual": 1},
                {"line": 4, "expected": 2, "actual": 3},
            ],
        )
        self.assertEqual(report["row_count"], 4)

    def test_no_ragged_rows_when_all_match(self) -> None:
        self.assertEqual(profile_csv("a,b\n1,2\n")["ragged_rows"], [])

    def test_blank_lines_are_skipped_and_counted_in_line_numbers(self) -> None:
        report = profile_csv("a,b\n\n1,2\n\n3\n")
        self.assertEqual(report["ragged_rows"], [{"line": 5, "expected": 2, "actual": 1}])
        self.assertEqual(report["row_count"], 2)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_headers_reported(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["duplicate_headers"],
            [{"name": "id", "line": 1, "indices": [0, 2]}],
        )
        self.assertEqual(report["column_count"], 3)

    def test_unique_headers_not_reported(self) -> None:
        self.assertEqual(profile_csv("a,b\n1,2\n")["duplicate_headers"], [])


class TestHighNull(unittest.TestCase):
    def test_high_null_columns_flagged(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(
            report["high_null_columns"],
            [{"name": "b", "index": 1, "null_rate": 0.666667}],
        )

    def test_threshold_is_configurable(self) -> None:
        report = profile_csv("a,b\n1,\n2,x\n", high_null_threshold=0.4)
        self.assertEqual([c["name"] for c in report["high_null_columns"]], ["b"])

    def test_no_high_null_when_fully_populated(self) -> None:
        self.assertEqual(profile_csv("a\n1\n2\n")["high_null_columns"], [])

    def test_invalid_threshold_rejected(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 0)
        self.assertEqual(report["type_drift"], [])
        self.assertEqual(report["ragged_rows"], [])

    def test_only_blank_lines(self) -> None:
        report = profile_csv("\n\n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only_has_zero_rows_and_null_rate(self) -> None:
        col = _col(profile_csv("a,b\n"), "a")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 0.0)
        self.assertEqual(col["null_count"], 0)
        self.assertIsNone(col["min"])

    def test_all_null_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        col = _col(report, "b")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 1.0)
        self.assertEqual(col["distinct_count"], 0)

    def test_invalid_arguments_rejected(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="\n")
        with self.assertRaises(TypeError):
            profile_csv(b"a\n1\n")


class TestIsoDates(unittest.TestCase):
    def test_valid_iso_dates_are_dates(self) -> None:
        col = _col(profile_csv("d\n2024-01-05\n2023-12-31\n"), "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-12-31", "2024-01-05"))

    def test_impossible_calendar_date_is_string(self) -> None:
        self.assertEqual(classify_cell("2024-02-30"), ("string", "2024-02-30"))

    def test_other_date_formats_are_not_iso_dates(self) -> None:
        self.assertEqual(classify_cell("01/02/2024")[0], "string")
        self.assertEqual(classify_cell("20240102")[0], "int")

    def test_date_column_with_one_bad_date_flags_drift(self) -> None:
        report = profile_csv("d\n2024-01-01\n2024-13-01\n2024-01-03\n")
        self.assertEqual([d["line"] for d in report["type_drift"]], [3])


class TestDeterminismAndShape(unittest.TestCase):
    def test_columns_in_header_order(self) -> None:
        report = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_json_serializable_and_repeatable(self) -> None:
        text = "a,b,c\n1,2.5,2024-01-01\nx,,true\n3\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)

    def test_multiline_quoted_field_reports_start_line(self) -> None:
        report = profile_csv('a\n"one\ntwo"\nx\n1\n2\n')
        self.assertEqual(report["ragged_rows"], [])
        self.assertEqual([d["line"] for d in report["type_drift"]], [2, 4])

    def test_custom_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n", delimiter=";")
        self.assertEqual(report["delimiter"], ";")
        self.assertEqual(_col(report, "b")["type"], "int")


if __name__ == "__main__":
    unittest.main()
