import json
import unittest

from repo_ready.csv_profiler_d26o7c_163 import classify_value, profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class ClassifyValueTest(unittest.TestCase):
    def test_kinds(self) -> None:
        cases = {
            "": "null",
            " NULL ": "null",
            "n/a": "null",
            "True": "bool",
            "no": "bool",
            "-42": "int",
            "3.5": "float",
            "1e3": "float",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "2024-1-01": "string",
            "inf": "string",
            "hello": "string",
        }
        for value, kind in cases.items():
            with self.subTest(value=value):
                self.assertEqual(classify_value(value), kind)


class ProfileCsvTest(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["row_count"], 0)
                self.assertIsNone(report["header_line"])
                self.assertTrue(all(not items for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b"])
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(column(report, "a")["type"], "string")

    def test_types_and_bounds(self) -> None:
        text = "id,price,active,joined,name\n3,1.5,true,2024-03-01,bob\n1,2,false,2023-12-31,amy\n2,,yes,2024-01-15,amy\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [(col["name"], col["type"]) for col in report["columns"]],
            [("id", "int"), ("price", "float"), ("active", "bool"), ("joined", "iso_date"), ("name", "string")],
        )
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        self.assertEqual((column(report, "price")["min"], column(report, "price")["max"]), (1.5, 2.0))
        self.assertEqual(column(report, "price")["null_count"], 1)
        self.assertEqual(column(report, "price")["null_rate"], 0.333333)
        self.assertEqual((column(report, "active")["min"], column(report, "active")["max"]), (False, True))
        self.assertEqual(column(report, "name")["distinct_count"], 2)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-02-29\n2021-07-04\n2024-13-01\n")
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2021-07-04", "2024-02-29"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [{"line": 4, "column": "day", "index": 0, "value": "2024-13-01", "expected": "iso_date", "actual": "string"}],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        report = profile_csv("qty,tag\n1,x\n\n2,y\nabc,z\n4.5,w\n")
        qty = column(report, "qty")
        self.assertEqual(qty["type"], "float")
        self.assertEqual((qty["min"], qty["max"]), (1.0, 4.5))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [{"line": 5, "column": "qty", "index": 0, "value": "abc", "expected": "float", "actual": "string"}],
        )

    def test_ragged_rows(self) -> None:
        report = profile_csv('a,b,c\n1,2,3\n4,5\n"multi\nline",7,8,9\n10,11,12\n')
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}, {"line": 4, "expected": 3, "actual": 4}],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "line": 2, "indices": [0, 2]}, {"name": "name", "line": 2, "indices": [1, 3]}],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,NA\n3,4\n", null_threshold=0.5)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "index": 1, "null_rate": 0.666667, "null_lines": [2, 3]}],
        )

    def test_delimiter_detection(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["delimiter"], ",")
        self.assertEqual(profile_csv("a;b\n", delimiter=",")["columns"][0]["name"], "a;b")

    def test_deterministic_and_json_serializable(self) -> None:
        text = "z,a,a\n1,2024-01-01,x\n,true,\nfoo,3.5\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first)["columns"][0]["name"], "z")


if __name__ == "__main__":
    unittest.main()
