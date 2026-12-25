import json
import unittest

from repo_ready.csv_profiler_d25o6a_003 import classify_value, profile_csv


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertIsNone(classify_value("  "))
        self.assertIsNone(classify_value("N/A"))
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("-42"), "int")
        self.assertEqual(classify_value("3.5e2"), "float")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("nan"), "string")


class TestProfileCsv(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = "id,price,active,joined,label\n1,2.5,true,2024-01-05,b\n2,3,false,2023-12-31,a\n3,,true,2024-03-01,b\n"
        report = profile_csv(text)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "joined", "label"])
        self.assertEqual(report["row_count"], 3)
        expected = {
            "id": ("int", 1, 3, 3),
            "price": ("float", 2.5, 3.0, 2),
            "active": ("bool", False, True, 2),
            "joined": ("iso_date", "2023-12-31", "2024-03-01", 3),
            "label": ("string", "a", "b", 2),
        }
        for name, (column_type, low, high, distinct) in expected.items():
            column = _column(report, name)
            self.assertEqual(column["type"], column_type, name)
            self.assertEqual((column["min"], column["max"]), (low, high), name)
            self.assertEqual(column["distinct_count"], distinct, name)
        price = _column(report, "price")
        self.assertEqual(price["null_count"], 1)
        self.assertAlmostEqual(price["null_rate"], 0.333333)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "n,code\n1,x\n2,y\nabc,z\n4,7\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "n")["type"], "int")
        self.assertEqual(_column(report, "n")["type_counts"], {"int": 3, "string": 1})
        self.assertEqual(_column(report, "n")["max"], 4)
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 4, "index": 0, "name": "n", "value": "abc", "expected": "int", "actual": "string"},
                {"line": 5, "index": 1, "name": "code", "value": "7", "expected": "string", "actual": "int"},
            ],
        )

    def test_ragged_rows_use_physical_line_numbers(self) -> None:
        text = 'a,b,c\n1,2,3\n\n4,5\n"multi\nline",6,7,8\n9,10,11\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 4, "expected": 3, "actual": 2}, {"line": 5, "expected": 3, "actual": 4}],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name, id,name,x\n1,a,2,b,c\n")
        self.assertEqual(report["dialect"]["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "indexes": [0, 2], "line": 2}, {"name": "name", "indexes": [1, 3], "line": 2}],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,null\n3,NA\n4,5\n"
        report = profile_csv(text, null_threshold=0.5)
        self.assertEqual(report["anomalies"]["high_null_columns"], [{"index": 1, "name": "b", "null_rate": 0.75}])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["dialect"]["header_line"])
        header_only = profile_csv("a,b\n")
        self.assertEqual(header_only["row_count"], 0)
        self.assertEqual(_column(header_only, "a")["type"], "string")
        self.assertEqual(_column(header_only, "a")["null_rate"], 0.0)
        self.assertEqual(header_only["anomalies"]["high_null_columns"], [])

    def test_iso_dates_and_invalid_dates(self) -> None:
        text = "day\n2024-02-29\n2024-13-01\n2023-01-15\n"
        report = profile_csv(text)
        column = _column(report, "day")
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-01-15", "2024-02-29"))
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 3)

    def test_detects_delimiter_and_bom(self) -> None:
        report = profile_csv(chr(0xFEFF) + "a;b\n1;2\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "a,b,a\n1,x,2024-01-01\n2.5,,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
