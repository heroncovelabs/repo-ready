import json
import unittest

from repo_ready.csv_profiler_d26o7b_027 import classify_value, profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_each_type_is_inferred(self):
        text = "i,f,b,d,s\n1,1.5,true,2024-01-02,abc\n-2,2e3,FALSE,1999-12-31,xyz\n"
        report = profile_csv(text)
        self.assertEqual(_col(report, "i")["type"], "int")
        self.assertEqual(_col(report, "f")["type"], "float")
        self.assertEqual(_col(report, "b")["type"], "bool")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(_col(report, "s")["type"], "string")
        self.assertEqual(report["type_drift"], [])

    def test_classify_value_covers_every_type(self):
        self.assertEqual(classify_value("7"), "int")
        self.assertEqual(classify_value("7.0"), "float")
        self.assertEqual(classify_value("True"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertIsNone(classify_value("  "))
        self.assertEqual(classify_value("x"), "string")

    def test_mixed_int_float_column_is_float_without_drift(self):
        report = profile_csv("v\n1\n2.5\n3\n")
        self.assertEqual(_col(report, "v")["type"], "float")
        self.assertEqual(report["type_drift"], [])
        self.assertEqual(_col(report, "v")["min"], 1.0)
        self.assertEqual(_col(report, "v")["max"], 3.0)

    def test_dominant_int_with_string_reports_drift_in_short_column(self):
        report = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual(len(report["type_drift"]), 1)
        drift = report["type_drift"][0]
        self.assertEqual(drift["line"], 4)
        self.assertEqual(drift["value"], "x")
        self.assertEqual(drift["expected_type"], "int")
        self.assertEqual(drift["actual_type"], "string")

    def test_date_drift_in_string_column_is_not_flagged_when_string_dominates(self):
        report = profile_csv("c\nfoo\nbar\n2024-01-01\n")
        self.assertEqual(_col(report, "c")["type"], "string")
        self.assertEqual([d["line"] for d in report["type_drift"]], [4])

    def test_int_cells_are_drift_when_column_is_mostly_text_with_float(self):
        report = profile_csv("c\na\nb\n1.5\n2\n")
        self.assertEqual(_col(report, "c")["type"], "string")
        self.assertEqual([d["line"] for d in report["type_drift"]], [4, 5])

    def test_tie_goes_to_first_seen_type(self):
        report = profile_csv("c\nx\n1\n")
        self.assertEqual(_col(report, "c")["type"], "string")
        self.assertEqual([d["line"] for d in report["type_drift"]], [3])

    def test_null_rate_distinct_and_bounds(self):
        report = profile_csv("a,b\n1,\n1,2024-03-01\n,2024-01-05\n")
        a = _col(report, "a")
        self.assertEqual(a["null_count"], 1)
        self.assertAlmostEqual(a["null_rate"], 1 / 3)
        self.assertEqual(a["distinct_count"], 1)
        self.assertEqual((a["min"], a["max"]), (1, 1))
        b = _col(report, "b")
        self.assertEqual(b["null_count"], 1)
        self.assertEqual(b["type"], "iso_date")
        self.assertEqual((b["min"], b["max"]), ("2024-01-05", "2024-03-01"))

    def test_bool_column_has_no_bounds(self):
        report = profile_csv("b\ntrue\nfalse\n")
        self.assertIsNone(_col(report, "b")["min"])
        self.assertIsNone(_col(report, "b")["max"])


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_reported_with_line_numbers(self):
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            report["ragged_rows"],
            [
                {"line": 3, "expected_fields": 3, "actual_fields": 2},
                {"line": 4, "expected_fields": 3, "actual_fields": 4},
            ],
        )
        self.assertEqual(report["row_count"], 1)

    def test_ragged_rows_excluded_from_column_stats(self):
        report = profile_csv("a,b\n1,2\nzzz\n3,4\n")
        self.assertEqual(_col(report, "a")["type"], "int")
        self.assertEqual(report["type_drift"], [])
        self.assertEqual(_col(report, "a")["distinct_count"], 2)

    def test_line_numbers_account_for_multiline_quoted_field(self):
        report = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual(report["ragged_rows"], [{"line": 4, "expected_fields": 2, "actual_fields": 1}])

    def test_blank_lines_are_skipped_but_counted_for_line_numbers(self):
        report = profile_csv("a\n1\n\nq\n")
        self.assertEqual(report["row_count"], 2)
        self.assertEqual([d["line"] for d in report["type_drift"]], [4])


class TestDuplicateAndNullAnomalies(unittest.TestCase):
    def test_duplicate_headers_reported(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["duplicate_headers"],
            [{"name": "id", "positions": [1, 3], "line": 1}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])

    def test_no_duplicate_headers_when_unique(self):
        self.assertEqual(profile_csv("a,b\n1,2\n")["duplicate_headers"], [])

    def test_high_null_columns_flagged_at_threshold(self):
        report = profile_csv("a,b,c\n1,,\n2,,x\n3,,\n", high_null_threshold=0.5)
        names = [h["column"] for h in report["high_null_columns"]]
        self.assertEqual(names, ["b", "c"])
        self.assertEqual(report["high_null_columns"][0]["null_rate"], 1.0)

    def test_high_null_threshold_is_respected(self):
        report = profile_csv("a,b\n1,\n2,x\n", high_null_threshold=0.6)
        self.assertEqual(report["high_null_columns"], [])

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestOutputShape(unittest.TestCase):
    def test_columns_follow_header_order(self):
        report = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3])

    def test_report_is_json_serializable_and_deterministic(self):
        text = "a;b\n1;2024-01-01\n2;x\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        self.assertEqual(first["dialect"]["delimiter"], ";")

    def test_explicit_delimiter_overrides_sniffing(self):
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report["header"], ["a", "b"])

    def test_invalid_delimiter_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="ab")


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["header"], [])
        self.assertIsNone(report["header_line"])
        self.assertEqual(report["row_count"], 0)
        json.dumps(report)

    def test_whitespace_only_text(self):
        report = profile_csv("\n\n   \n")
        self.assertEqual(report["columns"], [])

    def test_header_only(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        self.assertEqual(_col(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["high_null_columns"], [])

    def test_all_null_column(self):
        report = profile_csv("a,b\n1,\n2,\n")
        b = _col(report, "b")
        self.assertEqual(b["null_rate"], 1.0)
        self.assertEqual(b["distinct_count"], 0)
        self.assertIsNone(b["min"])


class TestIsoDates(unittest.TestCase):
    def test_valid_iso_dates(self):
        self.assertEqual(classify_value("2023-12-31"), "iso_date")

    def test_invalid_calendar_date_is_string(self):
        self.assertEqual(classify_value("2023-02-30"), "string")

    def test_non_iso_date_formats_are_string(self):
        self.assertEqual(classify_value("01/02/2024"), "string")
        self.assertEqual(classify_value("2024-1-2"), "string")

    def test_date_column_drift_detected(self):
        report = profile_csv("d\n2024-01-01\n2024-02-02\nlater\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(report["type_drift"][0]["line"], 4)
        self.assertEqual(_col(report, "d")["max"], "2024-02-02")


if __name__ == "__main__":
    unittest.main()
