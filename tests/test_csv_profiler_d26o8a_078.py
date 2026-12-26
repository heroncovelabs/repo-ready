import json
import unittest

from repo_ready.csv_profiler_d26o8a_078 import classify_value, profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class ClassifyValueTest(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertIsNone(classify_value("  "))
        self.assertIsNone(classify_value("N/A"))
        self.assertEqual(classify_value("Yes"), "bool")
        self.assertEqual(classify_value("-42"), "int")
        self.assertEqual(classify_value("3.5e2"), "float")
        self.assertEqual(classify_value("nan"), "string")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("hello"), "string")


class ProfileCsvTest(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = "id,price,active,name\n1,2.5,true,bob\n2,10,false,alice\n3,-1.25,yes,carol\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([col["name"] for col in report["columns"]], ["id", "price", "active", "name"])
        self.assertEqual(
            {col["name"]: col["type"] for col in report["columns"]},
            {"id": "int", "price": "float", "active": "bool", "name": "string"},
        )
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        self.assertEqual((column(report, "price")["min"], column(report, "price")["max"]), (-1.25, 10.0))
        self.assertEqual((column(report, "active")["min"], column(report, "active")["max"]), (False, True))
        self.assertEqual((column(report, "name")["min"], column(report, "name")["max"]), ("alice", "carol"))
        self.assertEqual(column(report, "active")["distinct_count"], 3)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_type_drift_reports_line_numbers(self) -> None:
        text = "id,qty\n1,5\n2,oops\n\n3,7\n4,true\n"
        report = profile_csv(text)
        qty = column(report, "qty")
        self.assertEqual(qty["type"], "int")
        self.assertEqual(qty["type_counts"], {"int": 2, "bool": 1, "string": 1})
        self.assertEqual((qty["min"], qty["max"]), (5, 7))
        self.assertEqual(
            [(d["line"], d["value"], d["actual"]) for d in report["anomalies"]["type_drift"]],
            [(3, "oops", "string"), (6, "true", "bool")],
        )

    def test_tied_kinds_fall_back_to_string(self) -> None:
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(column(report, "v")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_ragged_rows(self) -> None:
        text = 'a,b,c\n1,2,3\n4,5\n"multi\nline",8,9,10\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}, {"line": 4, "expected": 3, "actual": 4}],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("x,y,x,z,y\n1,2,3,4,5\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"line": 1, "name": "x", "columns": [0, 2]}, {"line": 1, "name": "y", "columns": [1, 4]}],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n4,\n"
        report = profile_csv(text)
        b = column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(
            report["anomalies"]["high_null_columns"], [{"column": 1, "name": "b", "null_rate": 0.75}]
        )
        self.assertEqual(profile_csv(text, null_threshold=0.8)["anomalies"]["high_null_columns"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n2024-02-29\n2024-13-01\n"
        report = profile_csv(text)
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 5,
                    "column": 0,
                    "name": "day",
                    "value": "2024-13-01",
                    "expected": "iso_date",
                    "actual": "string",
                }
            ],
        )

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["header"], [])
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertTrue(all(not items for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        a = column(report, "a")
        self.assertEqual((a["type"], a["null_rate"], a["min"], a["max"]), ("string", 0.0, None, None))
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_dialect_sniffing_and_override(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["header"], ["a", "b"])
        forced = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(forced["header"], ["a", "b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,when,score\n1,2024-01-01,1.5\n2,,x\n3,2024-01-02\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
