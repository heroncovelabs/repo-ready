import json
import unittest

from repo_ready.csv_profiler_d24e1_333 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_types_nulls_distinct_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "3,1.5,true,2024-01-31,beta\n"
            "1,2,no,2023-12-01,alpha\n"
            "2,,yes,2024-02-29,beta\n"
        )
        report = profile_csv(text)

        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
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
        self.assertEqual(
            column(report, "id"),
            {
                "index": 0,
                "name": "id",
                "type": "int",
                "count": 3,
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 3,
                "min": 1,
                "max": 3,
            },
        )
        price = column(report, "price")
        self.assertEqual((price["min"], price["max"]), (1.5, 2.0))
        self.assertEqual((price["null_count"], price["null_rate"]), (1, 0.333333))
        self.assertEqual(
            (column(report, "active")["min"], column(report, "active")["max"]),
            (False, True),
        )
        label = column(report, "label")
        self.assertEqual(label["distinct_count"], 2)
        self.assertEqual((label["min"], label["max"]), ("alpha", "beta"))

    def test_iso_dates_bounds_and_invalid_dates(self) -> None:
        text = "day\n2024-03-01\n2023-11-15\n2024-02-30\n2024-01-05\n"
        report = profile_csv(text)

        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-11-15", "2024-03-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": "day",
                    "index": 0,
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "2024-02-30",
                }
            ],
        )

    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "n,mixed\n1,a\n2,1\nx,b\n4,2\n5,c\n"
        report = profile_csv(text)

        n = column(report, "n")
        self.assertEqual(n["type"], "int")
        self.assertEqual((n["min"], n["max"]), (1, 5))
        self.assertEqual(n["distinct_count"], 5)
        self.assertEqual(column(report, "mixed")["type"], "string")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": "n",
                    "index": 0,
                    "expected": "int",
                    "actual": "string",
                    "value": "x",
                }
            ],
        )

    def test_int_and_float_values_widen_to_float(self) -> None:
        report = profile_csv("v\n1\n2.5\n-3\n")

        v = column(report, "v")
        self.assertEqual(v["type"], "float")
        self.assertEqual((v["min"], v["max"]), (-3.0, 2.5))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_ragged_rows_use_physical_line_numbers(self) -> None:
        text = 'a,b,c\n1,2,3\n\n4,5\n"multi\nline",7,8\n9,10,11,12\n'
        report = profile_csv(text)

        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 4, "expected": 3, "actual": 2},
                {"line": 7, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name, id,name,x\n1,a,2,b,c\n")

        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 1, "name": "id", "indexes": [0, 2]},
                {"line": 1, "name": "name", "indexes": [1, 3]},
            ],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,null\n4,x\n"
        report = profile_csv(text, high_null_threshold=0.75)

        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "index": 1, "null_rate": 0.75, "lines": [2, 3, 4]}],
        )
        self.assertEqual(
            profile_csv(text, high_null_threshold=0.8)["anomalies"]["high_null_columns"],
            [],
        )

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(
                report["anomalies"],
                {
                    "duplicate_headers": [],
                    "ragged_rows": [],
                    "high_null_columns": [],
                    "type_drift": [],
                },
            )

        header_only = profile_csv("a,b\n")
        self.assertEqual(header_only["column_count"], 2)
        self.assertEqual(column(header_only, "a")["null_rate"], 0.0)
        self.assertIsNone(column(header_only, "a")["min"])
        self.assertEqual(header_only["anomalies"]["high_null_columns"], [])

    def test_detects_dialect(self) -> None:
        report = profile_csv("a;b;c\r\n1;2,5;x\r\n")

        self.assertEqual(
            report["dialect"],
            {"delimiter": ";", "quotechar": '"', "line_terminator": "\r\n"},
        )
        self.assertEqual(column(report, "b")["min"], "2,5")
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter="|")["column_count"], 2)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,m\n1,2024-01-01,true\n2,,x\n,2024-01-02,false\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        self.assertEqual(
            [col["name"] for col in json.loads(first)["columns"]], ["z", "a", "m"]
        )

    def test_rejects_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
