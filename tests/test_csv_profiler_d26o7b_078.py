import json
import unittest

from repo_ready.csv_profiler_d26o7b_078 import profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class TestColumnTypes(unittest.TestCase):
    def test_mixed_types_are_inferred_per_column(self):
        text = "i,f,b,d,s\n1,1.5,true,2024-01-02,alpha\n2,2.5,false,2024-01-03,beta\n"
        report = profile_csv(text)
        self.assertEqual(
            [c["type"] for c in report["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_int_column_with_float_cell_folds_into_float(self):
        report = profile_csv("v\n1\n2\n3.5\n")
        col = _col(report, "v")
        self.assertEqual(col["type"], "float")
        self.assertEqual(report["anomalies"]["type_drift"], [])
        self.assertEqual(col["min"], 1.0)
        self.assertEqual(col["max"], 3.5)

    def test_non_dominant_cell_is_drift_with_line_number(self):
        report = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": "n",
                    "index": 0,
                    "value": "x",
                    "expected": "int",
                    "actual": "string",
                }
            ],
        )

    def test_short_column_still_reports_drift(self):
        report = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual(len(report["anomalies"]["type_drift"]), 1)
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 4)

    def test_tie_goes_to_class_seen_first(self):
        report = profile_csv("n\n1\nx\n")
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 3)
        report = profile_csv("n\nx\n1\n")
        self.assertEqual(_col(report, "n")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 3)

    def test_null_rate_distinct_count_and_bounds(self):
        report = profile_csv("a,b\n3,x\n,x\n1,\n3,\n")
        a = _col(report, "a")
        self.assertEqual(a["null_count"], 1)
        self.assertEqual(a["null_rate"], 0.25)
        self.assertEqual(a["distinct_count"], 2)
        self.assertEqual((a["min"], a["max"]), (1, 3))
        b = _col(report, "b")
        self.assertEqual(b["null_count"], 2)
        self.assertEqual(b["distinct_count"], 1)
        self.assertEqual((b["min"], b["max"]), ("x", "x"))

    def test_bool_bounds_are_none(self):
        col = _col(profile_csv("f\ntrue\nFalse\n"), "f")
        self.assertEqual(col["type"], "bool")
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])


class TestAnomalies(unittest.TestCase):
    def test_ragged_row_reported_and_excluded_from_stats(self):
        report = profile_csv("a,b\n1,2\n3\n4,5,6\n7,8\n")
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 2, "actual": 1},
             {"line": 4, "expected": 2, "actual": 3}],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(_col(report, "a")["null_count"], 0)
        self.assertEqual(_col(report, "a")["type"], "int")

    def test_duplicate_headers_reported(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "line": 1, "indexes": [0, 2]}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])

    def test_unique_headers_not_reported(self):
        report = profile_csv("a,b\n1,2\n")
        self.assertEqual(report["anomalies"]["duplicate_headers"], [])

    def test_high_null_columns_use_strict_threshold(self):
        text = "a,b,c\n1,,\n2,,x\n3,,y\n4,,\n"
        report = profile_csv(text)
        flagged = report["anomalies"]["high_null_columns"]
        self.assertEqual([f["name"] for f in flagged], ["b"])
        self.assertEqual(flagged[0]["null_rate"], 1.0)
        self.assertEqual(profile_csv("a\n1\n\n", high_null_threshold=0.0)["anomalies"]["high_null_columns"], [])

    def test_high_null_threshold_is_configurable(self):
        text = "a,b\n1,\n2,\n"
        self.assertEqual(profile_csv(text)["anomalies"]["high_null_columns"], [{"name": "b", "index": 1, "null_rate": 1.0}])
        flagged = profile_csv(text, high_null_threshold=1.0)["anomalies"]["high_null_columns"]
        self.assertEqual(flagged, [])
        flagged = profile_csv("a,b\n1,\n2,3\n")["anomalies"]["high_null_columns"]
        self.assertEqual(flagged, [])
        flagged = profile_csv("a,b\n1,\n2,3\n", high_null_threshold=0.25)["anomalies"]["high_null_columns"]
        self.assertEqual([f["name"] for f in flagged], ["b"])

    def test_drift_line_is_physical_line_of_record_start(self):
        text = 'a,b\n1,"multi\nline"\nx,2\n'
        report = profile_csv(text)
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 4)

    def test_blank_lines_are_skipped_but_counted_physically(self):
        report = profile_csv("a\n1\n\n2\nx\n")
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 5)


class TestIsoDates(unittest.TestCase):
    def test_valid_iso_dates_infer_iso_date_with_bounds(self):
        col = _col(profile_csv("d\n2024-02-29\n2023-12-31\n"), "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-12-31", "2024-02-29"))

    def test_impossible_date_is_string_drift(self):
        report = profile_csv("d\n2024-01-02\n2023-02-30\n2024-01-03\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 3)
        self.assertEqual(report["anomalies"]["type_drift"][0]["actual"], "string")

    def test_non_iso_date_format_is_drift(self):
        report = profile_csv("d\n2024-01-02\n02/01/2024\n2024-01-03\n")
        self.assertEqual(report["anomalies"]["type_drift"][0]["value"], "02/01/2024")


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_header_only(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        self.assertEqual(_col(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_all_null_column(self):
        report = profile_csv("a,b\n,1\n,2\n")
        a = _col(report, "a")
        self.assertEqual(a["type"], "string")
        self.assertEqual(a["null_rate"], 1.0)
        self.assertIsNone(a["min"])
        self.assertEqual(a["distinct_count"], 0)


class TestDeterminismAndSerialization(unittest.TestCase):
    TEXT = "b,a,c\n1,x,2024-01-01\n2,y,2024-01-02\n"

    def test_columns_follow_header_order(self):
        report = profile_csv(self.TEXT)
        self.assertEqual([c["name"] for c in report["columns"]], ["b", "a", "c"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_report_is_json_serializable_and_stable(self):
        first = json.dumps(profile_csv(self.TEXT), sort_keys=True)
        second = json.dumps(profile_csv(self.TEXT), sort_keys=True)
        self.assertEqual(first, second)
        json.loads(first)


if __name__ == "__main__":
    unittest.main()
