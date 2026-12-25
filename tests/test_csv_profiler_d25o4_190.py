import json
import unittest

from repo_ready.csv_profiler_d25o4_190 import classify_value, profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(classify_value("-42"), ("int", -42))
        self.assertEqual(classify_value("3.5"), ("float", 3.5))
        self.assertEqual(classify_value("1e3"), ("float", 1000.0))
        self.assertEqual(classify_value("TRUE"), ("bool", True))
        self.assertEqual(classify_value("2024-02-29"), ("iso_date", "2024-02-29"))
        self.assertEqual(classify_value("hello"), ("string", "hello"))

    def test_invalid_date_and_infinite_float_are_strings(self) -> None:
        self.assertEqual(classify_value("2023-02-30")[0], "string")
        self.assertEqual(classify_value("1e999")[0], "string")


class TestProfileCsv(unittest.TestCase):
    def test_types_and_bounds(self) -> None:
        text = (
            "id,price,active,day,label\n"
            "1,2.5,true,2024-01-03,b\n"
            "2,3,false,2023-12-31,a\n"
            "3,,TRUE,2024-01-01,b\n"
        )
        report = profile_csv(text)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "day", "label"])
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        price = column(report, "price")
        self.assertEqual((price["min"], price["max"]), (2.5, 3.0))
        self.assertEqual(price["null_count"], 1)
        self.assertAlmostEqual(price["null_rate"], 0.333333)
        self.assertEqual((column(report, "active")["min"], column(report, "active")["max"]), (False, True))
        day = column(report, "day")
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-01-03"))
        self.assertEqual(column(report, "label")["distinct_count"], 2)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "n,d\n1,2024-01-01\n2,2024-01-02\nabc,2024-01-03\n4,not-a-date\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual((column(report, "n")["min"], column(report, "n")["max"]), (1, 4))
        self.assertEqual(column(report, "d")["type"], "iso_date")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 4, "column": 0, "name": "n", "expected": "int", "actual": "string", "value": "abc"},
                {"line": 5, "column": 1, "name": "d", "expected": "iso_date", "actual": "string", "value": "not-a-date"},
            ],
        )

    def test_no_majority_falls_back_to_string(self) -> None:
        report = profile_csv("v\n1\ntrue\nx\n")
        self.assertEqual(column(report, "v")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}, {"line": 5, "expected": 3, "actual": 4}],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_multiline_quoted_field_keeps_start_line(self) -> None:
        text = 'a,b\n"x\ny",1\n2\n'
        report = profile_csv(text)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 1, "columns": [0, 2]},
                {"name": "name", "line": 1, "columns": [1, 3]},
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": 1, "name": "b", "null_rate": 0.666667, "lines": [2, 3]}],
        )

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertTrue(all(not v for v in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            report["columns"][0],
            {"index": 0, "name": "a", "type": "string", "null_count": 0, "null_rate": 0.0,
             "distinct_count": 0, "min": None, "max": None},
        )

    def test_sniffs_semicolon_dialect(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(column(report, "b")["type"], "int")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "a,a,d\n1,x,2024-05-01\n2.5,,2024-13-01\n3\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
