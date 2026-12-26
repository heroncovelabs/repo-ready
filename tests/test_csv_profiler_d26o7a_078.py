import json
import unittest

from repo_ready.csv_profiler_d26o7a_078 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_int_column(self):
        col = _col(profile_csv("n\n1\n-2\n+3\n"), "n")
        self.assertEqual(col["type"], "int")
        self.assertEqual((col["min"], col["max"]), (-2, 3))

    def test_float_absorbs_int_cells(self):
        report = profile_csv("v\n1\n2.5\n3\n")
        self.assertEqual(_col(report, "v")["type"], "float")
        self.assertEqual(report["anomalies"]["type_drift"], [])
        self.assertEqual((_col(report, "v")["min"], _col(report, "v")["max"]), (1.0, 3.0))

    def test_bool_column(self):
        col = _col(profile_csv("f\ntrue\nFALSE\n"), "f")
        self.assertEqual(col["type"], "bool")
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])

    def test_one_and_zero_are_ints_not_bools(self):
        self.assertEqual(_col(profile_csv("f\n1\n0\n"), "f")["type"], "int")

    def test_mixed_types_most_common_decides(self):
        report = profile_csv("a,b\n1,yes\n2,no\n3,1.5\n4,true\n")
        self.assertEqual(_col(report, "a")["type"], "int")
        self.assertEqual(_col(report, "b")["type"], "string")

    def test_string_column_bounds_are_lexical(self):
        col = _col(profile_csv("s\nbeta\nalpha\ngamma\n"), "s")
        self.assertEqual(col["type"], "string")
        self.assertEqual((col["min"], col["max"]), ("alpha", "gamma"))

    def test_null_rate_distinct_and_bounds(self):
        col = _col(profile_csv("n\n5\n  \n5\n 7 \n"), "n")
        self.assertEqual(col["null_count"], 1)
        self.assertEqual(col["null_rate"], 0.25)
        self.assertEqual(col["distinct_count"], 2)
        self.assertEqual((col["min"], col["max"]), (5, 7))


class TestTypeDrift(unittest.TestCase):
    def test_short_column_drift_is_reported_with_line(self):
        report = profile_csv("c\n1\n2\nx\n3\n")
        col = _col(report, "c")
        self.assertEqual(col["type"], "int")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [{"line": 4, "column": "c", "index": 0, "value": "x",
              "expected_type": "int", "actual_type": "string"}],
        )

    def test_drift_line_accounts_for_blank_lines_and_quoted_newlines(self):
        report = profile_csv('a,b\n1,"x\ny"\n\n2,z\nq,w\n')
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["column"]) for d in drift], [(6, "a")])
        self.assertEqual(report["row_count"], 3)

    def test_drift_cell_is_excluded_from_bounds(self):
        col = _col(profile_csv("c\n1\n9\nzz\n"), "c")
        self.assertEqual((col["min"], col["max"]), (1, 9))

    def test_drift_sorted_by_line_then_column(self):
        report = profile_csv("a,b\n1,x\n2,y\n3,4\nz,w\n")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual(
            [(d["line"], d["column"]) for d in drift],
            [(4, "b"), (5, "a")],
        )


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_lines(self):
        report = profile_csv("a,b\n1,2\n3\n4,5,6\n")
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 2, "actual": 1},
             {"line": 4, "expected": 2, "actual": 3}],
        )

    def test_missing_trailing_cells_count_as_null(self):
        report = profile_csv("a,b\n1,2\n3\n")
        self.assertEqual(_col(report, "b")["null_count"], 1)
        self.assertEqual(report["row_count"], 2)

    def test_surplus_cells_are_not_profiled(self):
        report = profile_csv("a\n1\n2,oops\n")
        self.assertEqual(report["column_count"], 1)
        self.assertEqual(_col(report, "a")["type"], "int")
        self.assertEqual(report["anomalies"]["type_drift"], [])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_names_reported_with_indices(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "line": 1, "indices": [0, 2]}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])

    def test_unique_headers_report_nothing(self):
        self.assertEqual(profile_csv("a,b\n1,2\n")["anomalies"]["duplicate_headers"], [])


class TestHighNullColumns(unittest.TestCase):
    def test_column_above_threshold_is_reported(self):
        report = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"index": 1, "name": "b", "null_rate": 0.666667}],
        )

    def test_threshold_is_configurable(self):
        report = profile_csv("a,b\n1,\n2,\n3,x\n", high_null_threshold=0.9)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_rate_equal_to_threshold_is_not_high(self):
        report = profile_csv("a\n\n1\n", high_null_threshold=0.5)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertIsNone(report["header_line"])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_blank_lines_only(self):
        report = profile_csv("\n\n\n")
        self.assertEqual(report["column_count"], 0)
        self.assertEqual(report["row_count"], 0)

    def test_header_only_has_string_columns_and_zero_rates(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_all_null_column(self):
        col = _col(profile_csv("a,b\n1,\n2,\n"), "b")
        self.assertEqual(col["null_rate"], 1.0)
        self.assertEqual(col["distinct_count"], 0)
        self.assertIsNone(col["min"])

    def test_non_string_input_rejected(self):
        with self.assertRaises(TypeError):
            profile_csv(None)


class TestIsoDates(unittest.TestCase):
    def test_iso_date_column(self):
        col = _col(profile_csv("d\n2024-01-31\n2023-12-01\n"), "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-12-01", "2024-01-31"))

    def test_impossible_calendar_date_is_string(self):
        report = profile_csv("d\n2024-01-01\n2024-02-28\n2024-02-30\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["actual_type"]) for d in drift], [(4, "string")])

    def test_non_iso_date_formats_are_not_dates(self):
        report = profile_csv("d\n01/02/2024\n01/03/2024\n")
        self.assertEqual(_col(report, "d")["type"], "string")


class TestReportShape(unittest.TestCase):
    TEXT = "b,a,c\n1,2024-01-01,x\n2,2024-01-02,\nq,bad,y\n"

    def test_columns_follow_header_order(self):
        report = profile_csv(self.TEXT)
        self.assertEqual([c["name"] for c in report["columns"]], ["b", "a", "c"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_report_is_json_serializable_and_deterministic(self):
        first = json.dumps(profile_csv(self.TEXT), sort_keys=True)
        second = json.dumps(profile_csv(self.TEXT), sort_keys=True)
        self.assertEqual(first, second)

    def test_delimiter_option(self):
        report = profile_csv("a;b\n1;2\n", delimiter=";")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
