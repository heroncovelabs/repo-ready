import json
import unittest

from repo_ready.csv_profiler_m23_b09 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "1,2.5,true,2024-01-31,alpha\n"
            "2,3,FALSE,2023-12-01,beta\n"
            "3,-1e1,true,2024-02-29,alpha\n"
        )
        report = profile_csv(text)
        self.assertEqual([col["name"] for col in report["columns"]], ["id", "price", "active", "joined", "label"])
        self.assertEqual([col["type"] for col in report["columns"]], ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        self.assertEqual((column(report, "price")["min"], column(report, "price")["max"]), (-10.0, 3.0))
        self.assertEqual((column(report, "active")["min"], column(report, "active")["max"]), (False, True))
        self.assertEqual(column(report, "joined")["min"], "2023-12-01")
        self.assertEqual(column(report, "joined")["max"], "2024-02-29")
        self.assertEqual(column(report, "label")["distinct_count"], 2)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates_reject_invalid_calendar_days(self) -> None:
        report = profile_csv("day\n2024-02-29\n2023-02-29\n2024-03-01\n")
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2024-02-29", "2024-03-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 3,
                    "column": "day",
                    "position": 1,
                    "value": "2023-02-29",
                    "expected": "iso_date",
                    "found": "string",
                }
            ],
        )

    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "qty,note\n1,a\n2,b\nmany,c\n4,d\n\n5.5,e\n"
        report = profile_csv(text)
        qty = column(report, "qty")
        self.assertEqual(qty["type"], "float")
        self.assertEqual((qty["min"], qty["max"]), (1.0, 5.5))
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(item["line"], item["value"], item["found"]) for item in drift], [(4, "many", "string")])

    def test_ragged_rows_use_physical_line_numbers(self) -> None:
        text = 'a,b,c\n1,2,3\n4,5\n"multi\nline",7,8,9\n10,11,12\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "found": 2}, {"line": 4, "expected": 3, "found": 4}],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)
        self.assertEqual(report["row_count"], 4)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 2, "name": "id", "positions": [1, 3]},
                {"line": 2, "name": "name", "positions": [2, 4]},
            ],
        )
        self.assertEqual([col["position"] for col in report["columns"]], [1, 2, 3, 4, 5])
        self.assertEqual(report["columns"][2]["min"], 2)

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,n/a\n4,x\n"
        report = profile_csv(text)
        b = column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (3, 0.75, 1))
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "position": 2, "null_rate": 0.75, "lines": [2, 3, 4]}],
        )
        self.assertEqual(profile_csv(text, high_null_threshold=0.8)["anomalies"]["high_null_columns"], [])

    def test_all_null_column_defaults_to_string(self) -> None:
        b = column(profile_csv("a,b\n1,\n2,\n"), "b")
        self.assertEqual((b["type"], b["min"], b["max"], b["null_rate"]), ("string", None, None, 1.0))

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "  \n"):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertTrue(all(items == [] for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([(col["null_rate"], col["distinct_count"]) for col in report["columns"]], [(0.0, 0), (0.0, 0)])

    def test_dialect_detection_and_override(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b"])
        forced = profile_csv("a|b\n1|2\n", delimiter=",")
        self.assertEqual(forced["dialect"]["delimiter"], ",")
        self.assertEqual([col["name"] for col in forced["columns"]], ["a|b"])

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "id,v,v\n1,2024-01-01,x\n2,oops\nz,2024-01-02,y,extra\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
