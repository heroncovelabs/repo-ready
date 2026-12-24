import json
import unittest

from repo_ready.csv_profiler_m23_b09 import classify_value, profile_csv


def column(report, name):
    return next(col for col in report["columns"] if col["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(classify_value("-42"), ("int", -42))
        self.assertEqual(classify_value("3.5e2"), ("float", 350.0))
        self.assertEqual(classify_value("TRUE"), ("bool", True))
        self.assertEqual(classify_value("2024-02-29")[0], "iso_date")
        self.assertEqual(classify_value("2023-02-29"), ("string", "2023-02-29"))
        self.assertEqual(classify_value("inf"), ("string", "inf"))


class TestProfileCsv(unittest.TestCase):
    def test_types_bounds_nulls_and_distinct(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "1,9.5,true,2024-01-03,b\n"
            "2,10,false,2023-12-31,a\n"
            "3,,true,2024-01-03,b\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["header"], ["id", "price", "active", "joined", "label"])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [col["type"] for col in report["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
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
        self.assertEqual((price["min"], price["max"]), (9.5, 10.0))
        self.assertEqual(price["null_count"], 1)
        self.assertEqual(price["null_rate"], round(1 / 3, 6))
        self.assertEqual(column(report, "active")["distinct_count"], 2)
        self.assertEqual(column(report, "label")["min"], "a")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-11-15\n2024-03-01\n")
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual(day["min"], "2023-11-15")
        self.assertEqual(day["max"], "2024-03-01")
        self.assertEqual(day["distinct_count"], 2)

    def test_mixed_types_report_type_drift(self) -> None:
        text = "qty,note\n1,x\n2,y\nmany,z\n4.5,w\n"
        report = profile_csv(text)
        qty = column(report, "qty")
        self.assertEqual(qty["type"], "string")
        self.assertEqual(qty["min"], "1")
        self.assertEqual(qty["max"], "many")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": 1,
                    "name": "qty",
                    "expected": "int",
                    "found": "string",
                    "value": "many",
                }
            ],
        )

    def test_ragged_rows_use_physical_line_numbers(self) -> None:
        text = 'a,b,c\n1,2,3\n\n4,5\n"multi\nline",7,8,9\n10,11,12\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 4, "expected": 3, "found": 2},
                {"line": 5, "expected": 3, "found": 4},
            ],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 1, "name": "id", "columns": [1, 3]},
                {"line": 1, "name": "name", "columns": [2, 4]},
            ],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,null\n4,ok\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": 2, "name": "b", "null_rate": 0.75, "lines": [2, 3, 4]}],
        )
        report = profile_csv(text, high_null_threshold=0.9)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_empty_input(self) -> None:
        for text in ("", "\n\n", "\N{ZERO WIDTH NO-BREAK SPACE}"):
            report = profile_csv(text)
            self.assertEqual(report["header"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(
                report["anomalies"],
                {
                    "ragged_rows": [],
                    "duplicate_headers": [],
                    "high_null_columns": [],
                    "type_drift": [],
                },
            )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["type"], "string")
        self.assertIsNone(column(report, "a")["min"])
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_dialect_sniffing_and_override(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(column(report, "b")["max"], 4)
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report["header"], ["a", "b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,a\n2024-01-01,1,x\nbad,,y,extra\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(
            [col["name"] for col in json.loads(first)["columns"]], ["z", "a", "a"]
        )


if __name__ == "__main__":
    unittest.main()
