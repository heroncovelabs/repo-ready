import json
import unittest

from repo_ready.csv_profiler_d27o9b_103 import profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class MixedTypesTests(unittest.TestCase):
    def test_int_column_with_one_string_reports_drift_at_line(self):
        report = profile_csv("a\n1\n2\nx\n3\n")
        self.assertEqual(_col(report, "a")["type"], "int")
        self.assertEqual(
            report["type_drift"],
            [
                {
                    "line": 4,
                    "column": "a",
                    "column_index": 1,
                    "value": "x",
                    "expected_type": "int",
                    "actual_type": "string",
                }
            ],
        )

    def test_short_column_still_reports_drift(self):
        report = profile_csv("a\n1\n2\nx\n3\n")
        self.assertEqual([d["line"] for d in report["type_drift"]], [4])

    def test_int_counts_as_float_once_column_holds_float(self):
        report = profile_csv("v\n1\n2.5\n3\n")
        col = _col(report, "v")
        self.assertEqual(col["type"], "float")
        self.assertEqual(report["type_drift"], [])
        self.assertEqual(col["min"], 1.0)
        self.assertEqual(col["max"], 3.0)

    def test_most_common_type_decides(self):
        report = profile_csv("v\nx\n1\n2\n3\n")
        self.assertEqual(_col(report, "v")["type"], "int")
        self.assertEqual([d["line"] for d in report["type_drift"]], [2])

    def test_mixed_types_per_column(self):
        text = "n,f,b,d,s\n1,1.5,true,2024-01-02,hi\n2,2.5,False,2024-01-03,yo\n"
        report = profile_csv(text)
        self.assertEqual(
            [_col(report, c)["type"] for c in "n f b d s".split()],
            ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual(report["type_drift"], [])
        self.assertEqual(_col(report, "b")["min"], False)
        self.assertEqual(_col(report, "b")["max"], True)

    def test_bool_is_not_int(self):
        report = profile_csv("b\ntrue\n1\nfalse\ntrue\n")
        self.assertEqual(_col(report, "b")["type"], "bool")
        self.assertEqual([d["line"] for d in report["type_drift"]], [3])

    def test_null_rates_distinct_and_bounds(self):
        report = profile_csv("a,b\n1,x\n,x\n3,\n1,y\n")
        a = _col(report, "a")
        self.assertEqual(a["null_count"], 1)
        self.assertEqual(a["null_rate"], 0.25)
        self.assertEqual(a["non_null_count"], 3)
        self.assertEqual(a["distinct_count"], 2)
        self.assertEqual((a["min"], a["max"]), (1, 3))
        b = _col(report, "b")
        self.assertEqual(b["distinct_count"], 2)
        self.assertEqual(b["null_count"], 1)

    def test_float_exponent_and_signs(self):
        report = profile_csv("v\n+1e3\n-.5\n2.\n")
        self.assertEqual(_col(report, "v")["type"], "float")

    def test_nan_and_inf_are_strings(self):
        report = profile_csv("v\n1.5\n2.5\n3.5\nnan\ninf\n")
        self.assertEqual(_col(report, "v")["type"], "float")
        self.assertEqual([d["line"] for d in report["type_drift"]], [5, 6])


class RaggedRowsTests(unittest.TestCase):
    def test_short_and_long_rows_reported_with_lines(self):
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            report["ragged_rows"],
            [
                {"line": 3, "expected_fields": 3, "actual_fields": 2},
                {"line": 4, "expected_fields": 3, "actual_fields": 4},
            ],
        )

    def test_missing_trailing_fields_count_as_nulls(self):
        report = profile_csv("a,b\n1,2\n3\n")
        b = _col(report, "b")
        self.assertEqual(b["null_count"], 1)
        self.assertEqual(b["row_count"], 2)

    def test_multiline_quoted_record_reports_start_line(self):
        report = profile_csv('a,b\n1,"x\ny"\n2\n')
        self.assertEqual(report["ragged_rows"], [{"line": 4, "expected_fields": 2, "actual_fields": 1}])

    def test_blank_lines_are_not_ragged(self):
        report = profile_csv("a,b\n\n1,2\n\n")
        self.assertEqual(report["ragged_rows"], [])
        self.assertEqual(report["row_count"], 1)


class DuplicateHeaderTests(unittest.TestCase):
    def test_duplicate_headers_reported(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["duplicate_headers"],
            [{"name": "id", "column_indexes": [1, 3]}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])

    def test_unique_headers_not_reported(self):
        self.assertEqual(profile_csv("a,b\n1,2\n")["duplicate_headers"], [])


class HighNullTests(unittest.TestCase):
    def test_high_null_columns_above_threshold(self):
        report = profile_csv("a,b,c\n1,,\n2,,x\n3,,\n4,y,\n")
        self.assertEqual(report["high_null_columns"], ["b", "c"])
        self.assertTrue(_col(report, "b")["high_null"])
        self.assertFalse(_col(report, "a")["high_null"])

    def test_threshold_is_strict(self):
        report = profile_csv("a\n1\n,\n", high_null_threshold=0.5)
        self.assertEqual(report["high_null_columns"], [])
        self.assertEqual(_col(report, "a")["null_rate"], 0.5)


class EmptyInputTests(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["type_drift"], [])

    def test_only_blank_lines(self):
        self.assertEqual(profile_csv("\n\n")["column_count"], 0)

    def test_header_only(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 2)
        a = _col(report, "a")
        self.assertEqual(a["null_rate"], 0.0)
        self.assertIsNone(a["min"])
        self.assertIsNone(a["max"])

    def test_all_null_column(self):
        report = profile_csv("a,b\n1,\n2,\n")
        self.assertEqual(_col(report, "b")["null_rate"], 1.0)
        self.assertEqual(_col(report, "b")["distinct_count"], 0)
        self.assertIn("b", report["high_null_columns"])

    def test_invalid_arguments_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="ab")
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class IsoDateTests(unittest.TestCase):
    def test_iso_dates_detected_with_bounds(self):
        report = profile_csv("d\n2024-02-29\n2023-12-31\n")
        d = _col(report, "d")
        self.assertEqual(d["type"], "iso_date")
        self.assertEqual((d["min"], d["max"]), ("2023-12-31", "2024-02-29"))

    def test_invalid_calendar_date_is_string(self):
        report = profile_csv("d\n2024-02-30\n2024-01-01\n2024-01-02\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual([d["value"] for d in report["type_drift"]], ["2024-02-30"])

    def test_non_iso_date_formats_are_strings(self):
        report = profile_csv("d\n01/02/2024\n01/03/2024\n2024-01-02\n")
        self.assertEqual(_col(report, "d")["type"], "string")
        self.assertEqual([d["line"] for d in report["type_drift"]], [4])


class DeterminismAndShapeTests(unittest.TestCase):
    TEXT = "b,a,c\n1,x,2024-01-01\n2,y,\n"

    def test_columns_in_header_order(self):
        report = profile_csv(self.TEXT)
        self.assertEqual([c["name"] for c in report["columns"]], ["b", "a", "c"])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3])

    def test_json_serializable_and_repeatable(self):
        first = json.dumps(profile_csv(self.TEXT), sort_keys=True)
        second = json.dumps(profile_csv(self.TEXT), sort_keys=True)
        self.assertEqual(first, second)

    def test_custom_delimiter_recorded(self):
        report = profile_csv("a;b\n1;2\n", delimiter=";")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["ragged_rows"], [])


if __name__ == "__main__":
    unittest.main()
