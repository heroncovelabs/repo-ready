import json
import unittest

from repo_ready.csv_profiler_d25o6b_015 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestMixedTypes(unittest.TestCase):
    def setUp(self):
        self.text = (
            "id,price,active,joined,label\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2,false,2023-12-31,beta\n"
            "3,,TRUE,,alpha\n"
        )
        self.report = profile_csv(self.text)

    def test_types(self):
        self.assertEqual(_col(self.report, "id")["type"], "int")
        self.assertEqual(_col(self.report, "price")["type"], "float")
        self.assertEqual(_col(self.report, "active")["type"], "bool")
        self.assertEqual(_col(self.report, "joined")["type"], "iso_date")
        self.assertEqual(_col(self.report, "label")["type"], "string")

    def test_null_rates_and_distinct(self):
        price = _col(self.report, "price")
        self.assertEqual(price["null_count"], 1)
        self.assertAlmostEqual(price["null_rate"], 1 / 3)
        self.assertEqual(_col(self.report, "id")["null_rate"], 0.0)
        self.assertEqual(_col(self.report, "label")["distinct_count"], 2)

    def test_bounds(self):
        self.assertEqual(_col(self.report, "id")["min"], 1)
        self.assertEqual(_col(self.report, "id")["max"], 3)
        self.assertEqual(_col(self.report, "price")["min"], 1.5)
        self.assertEqual(_col(self.report, "price")["max"], 2.0)
        self.assertIs(_col(self.report, "active")["min"], False)
        self.assertIs(_col(self.report, "active")["max"], True)
        self.assertEqual(_col(self.report, "label")["min"], "alpha")
        self.assertEqual(_col(self.report, "label")["max"], "beta")

    def test_report_shape_and_order(self):
        self.assertEqual(self.report["row_count"], 3)
        self.assertEqual(self.report["column_count"], 5)
        self.assertEqual([c["index"] for c in self.report["columns"]], [0, 1, 2, 3, 4])
        self.assertEqual(self.report["issues"], [])

    def test_json_round_trip_and_determinism(self):
        again = profile_csv(self.text)
        self.assertEqual(json.dumps(self.report, sort_keys=True), json.dumps(again, sort_keys=True))
        self.assertEqual(json.loads(json.dumps(self.report)), self.report)

    def test_all_null_column(self):
        report = profile_csv("a,b\n1,\n2,\n")
        col = _col(report, "b")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 1.0)
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])
        self.assertEqual(col["distinct_count"], 0)

    def test_int_and_float_merge_to_float(self):
        report = profile_csv("n\n1\n2.5\n-3\n")
        self.assertEqual(_col(report, "n")["type"], "float")
        self.assertEqual(_col(report, "n")["min"], -3.0)
        self.assertEqual(_col(report, "n")["max"], 2.5)

    def test_non_finite_and_odd_numbers_are_strings(self):
        report = profile_csv("x\nnan\ninf\n1e400\n1_000\n")
        self.assertEqual(_col(report, "x")["type"], "string")
        self.assertEqual(report["issues"], [])

    def test_empty_strings_are_nulls_and_whitespace_is_stripped(self):
        report = profile_csv("a\n  5 \n   \n")
        col = _col(report, "a")
        self.assertEqual(col["type"], "int")
        self.assertEqual(col["null_count"], 1)
        self.assertEqual(col["min"], 5)

    def test_custom_delimiter(self):
        report = profile_csv("a;b\n1;x\n2;y\n", delimiter=";")
        self.assertEqual(_col(report, "a")["type"], "int")
        self.assertEqual(_col(report, "b")["type"], "string")


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_report_exact_lines(self):
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = [i for i in report["issues"] if i["kind"] == "ragged_row"]
        self.assertEqual(
            ragged,
            [
                {"kind": "ragged_row", "line": 3, "column": None, "index": None, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 4, "column": None, "index": None, "expected": 3, "actual": 4},
            ],
        )

    def test_missing_fields_count_as_nulls_and_extra_are_ignored(self):
        report = profile_csv("a,b\n1\n2,3,4\n")
        self.assertEqual(_col(report, "b")["null_count"], 1)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["column_count"], 2)

    def test_line_numbers_account_for_quoted_multiline_fields_and_blank_lines(self):
        text = 'a,b\n\n"x\ny",1\n2\n'
        report = profile_csv(text)
        ragged = [i for i in report["issues"] if i["kind"] == "ragged_row"]
        self.assertEqual(len(ragged), 1)
        self.assertEqual(ragged[0]["line"], 5)

    def test_blank_lines_are_skipped(self):
        report = profile_csv("a\n\n1\n\n2\n")
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["issues"], [])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_detected_with_line(self):
        report = profile_csv("\nid,name,id\n1,a,2\n")
        dups = [i for i in report["issues"] if i["kind"] == "duplicate_header"]
        self.assertEqual(
            dups,
            [{"kind": "duplicate_header", "line": 2, "column": "id", "index": 2, "first_index": 0}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])

    def test_duplicate_columns_profiled_by_position(self):
        report = profile_csv("x,x\n1,a\n")
        self.assertEqual(_col_at(report, 0)["type"], "int")
        self.assertEqual(_col_at(report, 1)["type"], "string")


def _col_at(report, index):
    return report["columns"][index]


class TestHighNullAndDrift(unittest.TestCase):
    def test_high_null_column_flagged(self):
        report = profile_csv("a,b\n1,\n2,\n3,x\n")
        high = [i for i in report["issues"] if i["kind"] == "high_null_column"]
        self.assertEqual(len(high), 1)
        self.assertEqual(high[0]["column"], "b")
        self.assertIsNone(high[0]["line"])
        self.assertAlmostEqual(high[0]["null_rate"], 2 / 3)

    def test_threshold_is_strict_and_configurable(self):
        text = "a,b\n1,\n2,3\n"
        self.assertEqual([i for i in profile_csv(text)["issues"] if i["kind"] == "high_null_column"], [])
        strict = profile_csv(text, high_null_threshold=0.0)
        self.assertEqual(len([i for i in strict["issues"] if i["kind"] == "high_null_column"]), 1)

    def test_invalid_threshold_rejected(self):
        for bad in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                profile_csv("a\n1\n", high_null_threshold=bad)

    def test_type_drift_with_exact_lines(self):
        report = profile_csv("n,d\n1,2024-01-01\n2,2024-01-02\nx,2024-01-03\n4,oops\n")
        drift = [i for i in report["issues"] if i["kind"] == "type_drift"]
        self.assertEqual(
            drift,
            [
                {"kind": "type_drift", "line": 4, "column": "n", "index": 0, "expected": "int", "value": "x"},
                {"kind": "type_drift", "line": 5, "column": "d", "index": 1, "expected": "iso_date", "value": "oops"},
            ],
        )
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual(_col(report, "n")["max"], 4)

    def test_no_drift_when_majority_is_not_strict(self):
        report = profile_csv("a\n1\nx\n")
        self.assertEqual(_col(report, "a")["type"], "string")
        self.assertEqual(report["issues"], [])


class TestISODates(unittest.TestCase):
    def test_valid_dates_are_iso_date(self):
        report = profile_csv("d\n2024-02-29\n1999-12-31\n")
        col = _col(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual(col["min"], "1999-12-31")
        self.assertEqual(col["max"], "2024-02-29")

    def test_impossible_dates_are_strings(self):
        report = profile_csv("d\n2026-02-30\n2026-02-30\n")
        self.assertEqual(_col(report, "d")["type"], "string")

    def test_non_iso_dates_are_strings(self):
        report = profile_csv("d\n26/12/2026\n12/01/2026\n")
        self.assertEqual(_col(report, "d")["type"], "string")


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(
            profile_csv(""),
            {"row_count": 0, "column_count": 0, "columns": [], "issues": []},
        )

    def test_blank_only_text(self):
        self.assertEqual(profile_csv("\n\n")["column_count"], 0)

    def test_header_only(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 2)
        self.assertEqual(_col(report, "a")["null_rate"], 0.0)
        self.assertEqual(_col(report, "a")["type"], "string")
        self.assertIsNone(_col(report, "a")["min"])

    def test_non_string_rejected(self):
        with self.assertRaises(TypeError):
            profile_csv(None)

    def test_oversized_field_is_value_error(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n" + "x" * 200_000 + "\n")


if __name__ == "__main__":
    unittest.main()
