import json
import unittest

from repo_ready.csv_profiler_d26o8b_090 import profile_csv


class CsvProfilerTestCase(unittest.TestCase):
    def column(self, report: dict, name: str) -> dict:
        return next(col for col in report["columns"] if col["name"] == name)

    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "1,2.5,true,2024-01-31,beta\n"
            "3,10,FALSE,2023-12-01,alpha\n"
            "2,-1e2,true,2024-02-29,beta\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [(col["name"], col["type"]) for col in report["columns"]],
            [
                ("id", "int"),
                ("price", "float"),
                ("active", "bool"),
                ("joined", "iso_date"),
                ("label", "string"),
            ],
        )
        self.assertEqual((self.column(report, "id")["min"], self.column(report, "id")["max"]), (1, 3))
        price = self.column(report, "price")
        self.assertEqual((price["min"], price["max"]), (-100.0, 10.0))
        active = self.column(report, "active")
        self.assertEqual((active["min"], active["max"], active["distinct_count"]), (False, True, 2))
        label = self.column(report, "label")
        self.assertEqual((label["min"], label["max"], label["distinct_count"]), ("alpha", "beta", 2))
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-11-15\n2024-02-30\n2024-01-09\n"
        report = profile_csv(text)
        day = self.column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-11-15", "2024-03-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": 0,
                    "name": "day",
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "2024-02-30",
                }
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "n,s\n1,x\n2,y\n\nabc,z\n4,5\n"
        report = profile_csv(text)
        n = self.column(report, "n")
        self.assertEqual(n["type"], "int")
        self.assertEqual((n["min"], n["max"], n["distinct_count"]), (1, 4, 4))
        drift = [(d["line"], d["name"], d["actual"]) for d in report["anomalies"]["type_drift"]]
        self.assertEqual(drift, [(5, "n", "string"), (6, "s", "int")])

    def test_ragged_rows_and_multiline_records(self) -> None:
        text = 'a,b,c\n1,2,3\n4,5\n"multi\nline",7,8,9\n10,11,12\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected_fields": 3, "actual_fields": 2},
                {"line": 4, "expected_fields": 3, "actual_fields": 4},
            ],
        )
        c = self.column(report, "c")
        self.assertEqual(c["null_count"], 1)
        self.assertEqual(c["null_rate"], 0.25)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name, id,name,x\n1,a,2,b,3\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "columns": [0, 2]}, {"name": "name", "columns": [1, 3]}],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,null\n4,7\n"
        report = profile_csv(text, high_null_threshold=0.5)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": 1, "name": "b", "null_rate": 0.75}],
        )
        self.assertEqual(self.column(report, "a")["null_rate"], 0.0)

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])
            self.assertTrue(all(not items for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        a = self.column(report, "a")
        self.assertEqual((a["type"], a["null_rate"], a["min"], a["max"]), ("string", 0.0, None, None))
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_dialect_detection(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b"])
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter="|")["dialect"]["delimiter"], "|")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "x,y,x\n1,2024-01-01,true\n2.5,,maybe\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)

    def test_overflowing_float_is_string(self) -> None:
        report = profile_csv("v\n1.5\n1e999\n2.5\n")
        self.assertEqual(self.column(report, "v")["max"], 2.5)
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
