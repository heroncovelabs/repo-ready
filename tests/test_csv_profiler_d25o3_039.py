import json
import unittest

from repo_ready.csv_profiler_d25o3_039 import classify_value, profile_csv


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_types(self) -> None:
        cases = {
            "42": "int",
            "-7": "int",
            "3.5": "float",
            ".5": "float",
            "1e3": "float",
            "TRUE": "bool",
            "false": "bool",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "2024-1-01": "string",
            "abc": "string",
            "nan": "string",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(classify_value(value), expected)

    def test_nulls(self) -> None:
        for value in ("", "  ", "NA", "n/a", "null", "None"):
            with self.subTest(value=value):
                self.assertIsNone(classify_value(value))


class TestProfileCsv(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["header"], [])
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(
                    report["anomalies"],
                    {"ragged_rows": [], "duplicate_headers": [], "high_null_columns": [], "type_drift": []},
                )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            report["columns"][0],
            {
                "index": 0,
                "name": "a",
                "type": "string",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 0,
                "min": None,
                "max": None,
            },
        )
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_column_stats(self) -> None:
        text = "id,price,active,name\n1,2.5,true,bob\n2,3,false,amy\n3,,TRUE,bob\n"
        report = profile_csv(text)
        self.assertEqual([column["name"] for column in report["columns"]], ["id", "price", "active", "name"])
        identifier = _column(report, "id")
        self.assertEqual((identifier["type"], identifier["min"], identifier["max"]), ("int", 1, 3))
        self.assertEqual(identifier["distinct_count"], 3)
        price = _column(report, "price")
        self.assertEqual((price["type"], price["min"], price["max"]), ("float", 2.5, 3.0))
        self.assertEqual((price["null_count"], price["null_rate"]), (1, 0.333333))
        active = _column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        name = _column(report, "name")
        self.assertEqual((name["type"], name["distinct_count"]), ("string", 2))
        self.assertEqual((name["min"], name["max"]), ("amy", "bob"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,label\n1,a\n2,b\nmany,c\n4,5\n"
        report = profile_csv(text)
        qty = _column(report, "qty")
        self.assertEqual((qty["type"], qty["min"], qty["max"]), ("int", 1, 4))
        self.assertEqual(qty["distinct_count"], 4)
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 4, "index": 0, "column": "qty", "expected": "int", "actual": "string", "value": "many"},
                {"line": 5, "index": 1, "column": "label", "expected": "string", "actual": "int", "value": "5"},
            ],
        )

    def test_type_tie_uses_fixed_order(self) -> None:
        report = profile_csv("v\nx\n1\n")
        self.assertEqual(_column(report, "v")["type"], "int")
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 2)

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n2024-01-15\n2024-13-01\n"
        report = profile_csv(text)
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-03-01"))
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(item["line"], item["actual"]) for item in drift], [(5, "string")])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}, {"line": 5, "expected": 3, "actual": 4}],
        )
        c = _column(report, "c")
        self.assertEqual((c["null_count"], c["min"], c["max"]), (1, 3, 8))

    def test_line_numbers_follow_multiline_fields(self) -> None:
        text = 'a,b\n"x\ny",1\n\nz\n'
        report = profile_csv(text)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 5, "expected": 2, "actual": 1}])

    def test_duplicate_headers(self) -> None:
        text = "\nid,name, id,name,x\n1,a,2,b,c\n"
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"line": 2, "name": "id", "indexes": [0, 2]}, {"line": 2, "name": "name", "indexes": [1, 3]}],
        )
        self.assertEqual([column["index"] for column in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n4\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"index": 1, "name": "b", "null_rate": 0.75, "lines": [2, 3, 5]}],
        )
        self.assertEqual(profile_csv(text, null_threshold=0.8)["anomalies"]["high_null_columns"], [])

    def test_delimiter_detection(self) -> None:
        self.assertEqual(profile_csv("a;b;c\n1;2;3\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["delimiter"], ",")
        self.assertEqual(profile_csv("a;b\n", delimiter=",")["header"], ["a;b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "a,b,a\n1,2024-01-01,x\n2.5,,y\nz,2024-02-01\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first), profile_csv(text))


if __name__ == "__main__":
    unittest.main()
