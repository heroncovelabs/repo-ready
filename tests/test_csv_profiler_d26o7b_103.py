import json
import unittest

from repo_ready.csv_profiler_d26o7b_103 import profile_csv


def _column(report, name):
    return next(column for column in report["columns"] if column["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "3,1.5,true,2024-02-29,beta\n"
            "1,2,false,2023-12-31,alpha\n"
            "2,10.25,yes,2024-01-15,beta\n"
        )
        report = profile_csv(text)
        self.assertEqual([column["name"] for column in report["columns"]], ["id", "price", "active", "joined", "label"])
        self.assertEqual([column["type"] for column in report["columns"]], ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        self.assertEqual((_column(report, "price")["min"], _column(report, "price")["max"]), (1.5, 10.25))
        self.assertEqual((_column(report, "active")["min"], _column(report, "active")["max"]), (False, True))
        self.assertEqual((_column(report, "label")["min"], _column(report, "label")["max"]), ("alpha", "beta"))
        self.assertEqual(_column(report, "label")["distinct_count"], 2)
        self.assertEqual(report["row_count"], 3)

    def test_iso_dates_and_invalid_calendar_dates(self) -> None:
        text = "day\n2024-01-01\n2023-06-30\n2024-02-30\n"
        report = profile_csv(text)
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-06-30", "2024-01-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [{"line": 4, "column": "day", "index": 0, "expected": "iso_date", "actual": "string", "value": "2024-02-30"}],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,note\n1,a\n2,b\nmany,c\n4.5,d\n"
        report = profile_csv(text)
        qty = _column(report, "qty")
        self.assertEqual(qty["type"], "float")
        self.assertEqual(qty["type_counts"], {"float": 1, "int": 2, "string": 1})
        self.assertEqual((qty["min"], qty["max"]), (1.0, 4.5))
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(item["line"], item["value"], item["actual"]) for item in drift], [(4, "many", "string")])

    def test_null_rate_and_distinct_counts(self) -> None:
        text = "a,b\n1,\n1,NA\n2,x\n,null\n"
        report = profile_csv(text)
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"], a["distinct_count"]), (1, 0.25, 2))
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (3, 0.75, 1))


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_use_physical_line_numbers(self) -> None:
        text = 'a,b,c\n1,2,3\n\n4,5\n"multi\nline",7,8,9\n10,11,12\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 4, "expected": 3, "actual": 2}, {"line": 5, "expected": 3, "actual": 4}],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nname,age,name\nx,1,y\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"], [{"line": 2, "name": "name", "indices": [0, 2]}]
        )
        self.assertEqual([column["index"] for column in report["columns"]], [0, 1, 2])

    def test_high_null_columns(self) -> None:
        text = "id,comment\n1,\n2,ok\n3,\n"
        report = profile_csv(text, high_null_threshold=0.5)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "comment", "index": 1, "null_rate": 0.666667, "lines": [2, 4]}],
        )


class TestEdgeCasesAndDeterminism(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])
            self.assertTrue(all(not items for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([(column["type"], column["null_rate"]) for column in report["columns"]], [("string", 0.0)] * 2)

    def test_detects_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([column["type"] for column in report["columns"]], ["int", "string"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,a\n1,2024-01-01,true\n,x\nq,2024-01-02,false,extra\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual([column["name"] for column in json.loads(first)["columns"]], ["z", "a", "a"])


if __name__ == "__main__":
    unittest.main()
