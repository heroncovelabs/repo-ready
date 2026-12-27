import json
import unittest

from repo_ready.csv_profiler_d27o9b_003 import profile_csv

class TestCsvProfiler(unittest.TestCase):
    def test_mixed_types_and_drift(self) -> None:
        text = (
            "id,amount,active,label\n"
            "2,2.5,TRUE,beta\n"
            "3,1,false,alpha\n"
            "oops,3e0,false,beta\n"
            "2,NA,,gamma\n"
        )
        report = profile_csv(text)
        columns = report["columns"]
        self.assertEqual(report["row_count"], 4)
        self.assertEqual([column["name"] for column in columns], ["id", "amount", "active", "label"])
        self.assertEqual([column["type"] for column in columns], ["int", "float", "bool", "string"])
        self.assertEqual([column["distinct_count"] for column in columns], [3, 3, 2, 3])
        self.assertEqual([column["null_rate"] for column in columns], [0.0, 0.25, 0.25, 0.0])
        self.assertEqual(
            [(column["min"], column["max"]) for column in columns],
            [(2, 3), (1.0, 3.0), (False, True), ("alpha", "gamma")],
        )
        self.assertEqual(
            report["anomalies"],
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "column": "id",
                    "column_index": 1,
                    "expected_type": "int",
                    "actual_type": "string",
                }
            ],
        )

    def test_ragged_rows_and_physical_line_numbers(self) -> None:
        text = 'id;note\r\n1;"first\r\nsecond; still quoted"\r\n\r\n2\r\n3;ok;extra\r\n'
        report = profile_csv(text)
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["columns"][1]["null_count"], 1)
        self.assertEqual(report["columns"][1]["null_rate"], 1 / 3)
        self.assertEqual(report["columns"][1]["min"], "first\r\nsecond; still quoted")
        self.assertEqual(
            [(item["kind"], item["line"], item["actual_fields"]) for item in report["anomalies"]],
            [("ragged_row", 5, 1), ("ragged_row", 6, 3)],
        )

    def test_duplicate_headers_remain_separate_columns(self) -> None:
        report = profile_csv("\ufeff\nx,x,y,x\n1,true,blue,9\n2,false,red,8\n")
        self.assertEqual([column["name"] for column in report["columns"]], ["x", "x", "y", "x"])
        self.assertEqual([column["type"] for column in report["columns"]], ["int", "bool", "string", "int"])
        self.assertEqual(
            [
                (item["kind"], item["line"], item["column_index"], item["first_column_index"])
                for item in report["anomalies"]
            ],
            [("duplicate_header", 2, 2, 1), ("duplicate_header", 2, 4, 1)],
        )

    def test_empty_input_and_header_only(self) -> None:
        for text in ("", "\n\r\n", "\ufeff", " \n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual((report["row_count"], report["columns"], report["anomalies"]), (0, [], []))
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["anomalies"], [])
        for column in report["columns"]:
            self.assertEqual(column["type"], "string")
            self.assertEqual(column["null_rate"], 0.0)
            self.assertEqual(column["distinct_count"], 0)
            self.assertIsNone(column["min"])
            self.assertIsNone(column["max"])

    def test_iso_dates_validate_calendar_dates(self) -> None:
        report = profile_csv("day\n2024-02-29\n2023-12-31\n2023-02-29\n2024-2-01\n2025-01-01\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-12-31", "2025-01-01"))
        self.assertEqual(column["distinct_count"], 5)
        self.assertEqual(
            [(item["kind"], item["line"], item["actual_type"]) for item in report["anomalies"]],
            [("type_drift", 4, "string"), ("type_drift", 5, "string")],
        )

    def test_high_null_includes_missing_cells_and_threshold_boundary(self) -> None:
        text = "\nkey\toptional\n1\tpresent\n2\n3\tNull\n4\talso present\n"
        report = profile_csv(text, high_null_threshold=0.5)
        self.assertEqual(report["dialect"]["delimiter"], "\t")
        self.assertEqual(report["columns"][1]["null_count"], 2)
        self.assertEqual(report["columns"][1]["null_rate"], 0.5)
        self.assertEqual(
            [(item["kind"], item["line"]) for item in report["anomalies"]],
            [("high_null", 2), ("ragged_row", 4)],
        )
        stricter_threshold = profile_csv(text, high_null_threshold=0.75)
        self.assertEqual([item["kind"] for item in stricter_threshold["anomalies"]], ["ragged_row"])

    def test_multiline_drift_points_to_start_of_record(self) -> None:
        report = profile_csv('id,amount\n1,3\n2,"bad\namount"\n3,4\n')
        self.assertEqual(
            [(item["kind"], item["line"]) for item in report["anomalies"]],
            [("type_drift", 3)],
        )

    def test_report_is_deterministic_and_strict_json_serializable(self) -> None:
        text = 'value|note\n1e400|"say ""hi"""\n1.5|ok\n2|ok\n'
        report = profile_csv(text)
        self.assertEqual(report["dialect"]["delimiter"], "|")
        self.assertEqual(report["columns"][0]["type"], "float")
        self.assertEqual(report["columns"][1]["max"], 'say "hi"')
        self.assertEqual(
            [(item["kind"], item["line"]) for item in report["anomalies"]],
            [("type_drift", 2)],
        )
        encoded = json.dumps(report, allow_nan=False)
        self.assertEqual(json.dumps(profile_csv(text), allow_nan=False), encoded)
        self.assertEqual(json.loads(encoded), report)

    def test_explicit_delimiter_and_quote_character(self) -> None:
        report = profile_csv("name:count\n'left:right':4\n", delimiter=":", quotechar="'")
        self.assertEqual(report["columns"][0]["max"], "left:right")
        self.assertEqual(report["columns"][1]["min"], 4)
        self.assertEqual(report["anomalies"], [])

if __name__ == "__main__":
    unittest.main()
