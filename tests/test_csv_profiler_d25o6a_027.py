import json
import unittest

from repo_ready.csv_profiler_d25o6a_027 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_types_bounds_nulls_and_distinct_counts(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "3,1.5,true,2024-01-31,beta\n"
            "1,2,FALSE,2023-12-01,alpha\n"
            "2,,true,2024-02-29,alpha\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([col["name"] for col in report["columns"]], ["id", "price", "active", "joined", "label"])
        self.assertEqual(
            column(report, "id"),
            {
                "index": 1,
                "name": "id",
                "type": "int",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 3,
                "min": 1,
                "max": 3,
            },
        )
        price = column(report, "price")
        self.assertEqual((price["type"], price["min"], price["max"]), ("float", 1.5, 2.0))
        self.assertEqual((price["null_count"], price["null_rate"]), (1, 0.333333))
        active = column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        self.assertEqual(active["distinct_count"], 2)
        label = column(report, "label")
        self.assertEqual((label["type"], label["distinct_count"]), ("string", 2))
        self.assertEqual((label["min"], label["max"]), ("alpha", "beta"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-11-15\n2024-02-30\n2024-01-01\n"
        report = profile_csv(text)
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-11-15", "2024-03-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [{"line": 4, "column": 1, "name": "day", "value": "2024-02-30", "expected": "iso_date", "actual": "string"}],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "n,flag\n1,true\n2,false\nthree,true\n4,7\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(column(report, "n")["max"], 4)
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(item["line"], item["name"], item["actual"]) for item in drift], [(4, "n", "string"), (5, "flag", "int")])

    def test_ragged_rows_use_physical_start_lines(self) -> None:
        text = 'a,b,c\n1,2,3\n\n4,5\n"multi\nline",8,9,10\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 4, "expected_fields": 3, "actual_fields": 2},
                {"line": 5, "expected_fields": 3, "actual_fields": 4},
            ],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("x,y,x,z,y\n1,2,3,4,5\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "x", "columns": [1, 3]}, {"name": "y", "columns": [2, 5]}],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,null\n4,x\n"
        report = profile_csv(text, null_threshold=0.75)
        self.assertEqual(report["anomalies"]["high_null_columns"], [{"column": 2, "name": "b", "null_rate": 0.75}])
        self.assertEqual(profile_csv(text, null_threshold=0.8)["anomalies"]["high_null_columns"], [])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", chr(0xFEFF)):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertTrue(all(items == [] for items in report["anomalies"].values()))

    def test_header_only_input(self) -> None:
        report = profile_csv("\na,b\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(column(report, "a")["type"], "string")
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2.5\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(column(report, "b")["type"], "float")
        self.assertEqual(profile_csv("only\n1\n")["dialect"]["delimiter"], ",")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "k,v,k\n1,2024-01-01,x\n2,,y,extra\nz,2024-05-05,x\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        self.assertEqual(json.loads(first), profile_csv(text))


if __name__ == "__main__":
    unittest.main()
