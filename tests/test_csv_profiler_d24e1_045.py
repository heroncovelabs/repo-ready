import json
import unittest

from repo_ready.csv_profiler_d24e1_045 import classify, profile_csv


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


class TestClassify(unittest.TestCase):
    def test_cell_types(self) -> None:
        cases = {
            "": "null",
            " N/A ": "null",
            "NULL": "null",
            "TRUE": "bool",
            "false": "bool",
            "-42": "int",
            "3.5": "float",
            "1e3": "float",
            ".5": "float",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "2024-1-01": "string",
            "nan": "string",
            "hello": "string",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(classify(value), expected)


class TestProfileCsv(unittest.TestCase):
    def test_schema_inference(self) -> None:
        text = "id,price,active,joined,label\n1,2.5,true,2024-01-05,a\n2,3,false,2023-12-31,b\n3,,true,2024-03-01,a\n"
        report = profile_csv(text)
        self.assertEqual(report["dialect"], {"delimiter": ","})
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "joined", "label"])
        self.assertEqual(
            report["columns"][0],
            {
                "position": 1,
                "name": "id",
                "type": "int",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 3,
                "min": 1,
                "max": 3,
            },
        )
        price = _column(report, "price")
        self.assertEqual((price["type"], price["min"], price["max"]), ("float", 2.5, 3.0))
        self.assertEqual((price["null_count"], price["null_rate"]), (1, 0.333333))
        active = _column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        label = _column(report, "label")
        self.assertEqual((label["type"], label["distinct_count"]), ("string", 2))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-12-31\n2024-02-29\n2024-13-01\n")
        day = _column(report, "day")
        self.assertEqual((day["type"], day["min"], day["max"]), ("iso_date", "2023-12-31", "2024-03-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 5,
                    "position": 1,
                    "name": "day",
                    "value": "2024-13-01",
                    "expected": "iso_date",
                    "actual": "string",
                }
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "a,b\n1,x\n2,y\noops,z\n4,5\n"
        report = profile_csv(text, delimiter=",")
        self.assertEqual(_column(report, "a")["type"], "int")
        self.assertEqual((_column(report, "a")["min"], _column(report, "a")["max"]), (1, 4))
        self.assertEqual(_column(report, "b")["type"], "string")
        drift = [(d["line"], d["name"], d["actual"]) for d in report["anomalies"]["type_drift"]]
        self.assertEqual(drift, [(4, "a", "string"), (5, "b", "int")])

    def test_ints_widen_to_float_without_drift(self) -> None:
        report = profile_csv("x\n1\n2.5\n3\n")
        self.assertEqual(_column(report, "x")["type"], "float")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text, delimiter=",")
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected_fields": 3, "actual_fields": 2},
                {"line": 5, "expected_fields": 3, "actual_fields": 4},
            ],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_multiline_quoted_field_keeps_start_line(self) -> None:
        text = 'a,b\n"line one\nline two",1\nx\n'
        report = profile_csv(text, delimiter=",")
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 4, "expected_fields": 2, "actual_fields": 1}])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid, name ,id,name,x\n1,a,2,b,c\n", delimiter=",")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 2, "name": "id", "positions": [1, 3]},
                {"line": 2, "name": "name", "positions": [2, 4]},
            ],
        )
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,ok\n"
        report = profile_csv(text, null_threshold=0.5)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"position": 2, "name": "b", "null_rate": 0.666667, "lines": [2, 3]}],
        )

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \r\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["row_count"], 0)
                self.assertIsNone(report["header_line"])
                self.assertEqual(report["columns"], [])
                self.assertTrue(all(not items for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            report["columns"][1],
            {
                "position": 2,
                "name": "b",
                "type": "string",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 0,
                "min": None,
                "max": None,
            },
        )
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,id,v\n1,2,x\n3\n,,2024-01-01\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
