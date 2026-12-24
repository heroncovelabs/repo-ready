import json
import unittest

from repo_ready.csv_profiler_d24e1_069 import profile_csv


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,score,active,joined,name\n"
            "3,1.5,true,2024-02-29,carol\n"
            "1,2,false,2023-12-31,alice\n"
            "2,-0.25,TRUE,2024-01-15,bob\n"
        )
        report = profile_csv(text)
        types = [(column["name"], column["type"]) for column in report["columns"]]
        self.assertEqual(
            types,
            [("id", "int"), ("score", "float"), ("active", "bool"), ("joined", "iso_date"), ("name", "string")],
        )
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        self.assertEqual((_column(report, "score")["min"], _column(report, "score")["max"]), (-0.25, 2.0))
        self.assertEqual((_column(report, "active")["min"], _column(report, "active")["max"]), (False, True))
        self.assertEqual((_column(report, "name")["min"], _column(report, "name")["max"]), ("alice", "carol"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates_bounds_and_invalid_dates(self) -> None:
        text = "day\n2024-03-01\n2023-01-09\n2024-02-30\n2024-12-31\n"
        report = profile_csv(text)
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-01-09", "2024-12-31"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": "day",
                    "position": 1,
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "2024-02-30",
                }
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,label\n1,a\n2,b\nmany,c\n4.5,7\n5,d\n"
        report = profile_csv(text)
        qty = _column(report, "qty")
        self.assertEqual(qty["type"], "float")
        self.assertEqual(qty["type_counts"], {"int": 3, "float": 1, "string": 1})
        self.assertEqual((qty["min"], qty["max"]), (1.0, 5.0))
        self.assertEqual(_column(report, "label")["type"], "string")
        drift = [(item["line"], item["column"], item["actual"]) for item in report["anomalies"]["type_drift"]]
        self.assertEqual(drift, [(4, "qty", "string"), (5, "label", "int")])

    def test_null_rates_and_distinct_counts(self) -> None:
        text = "a,b\n1,x\nNULL,x\n,y\nn/a,x\n"
        report = profile_csv(text)
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"], a["distinct_count"]), (3, 0.75, 1))
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (0, 0.0, 2))
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "a", "position": 1, "null_count": 3, "null_rate": 0.75}],
        )
        self.assertEqual(profile_csv(text, null_threshold=0.8)["anomalies"]["high_null_columns"], [])

    def test_all_null_column_is_string(self) -> None:
        a = profile_csv("a,b\n,1\n,2\n")["columns"][0]
        self.assertEqual((a["type"], a["min"], a["max"], a["null_rate"]), ("string", None, None, 1.0))


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}, {"line": 5, "expected": 3, "actual": 4}],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name, id ,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"line": 1, "name": "id", "positions": [1, 3]}, {"line": 1, "name": "name", "positions": [2, 4]}],
        )
        self.assertEqual([column["position"] for column in report["columns"]], [1, 2, 3, 4, 5])

    def test_line_numbers_follow_multiline_fields_and_blank_lines(self) -> None:
        text = '\nk,v\n1,"two\nlines"\nbad,x\n2,y\n'
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 2)
        drift = [(item["line"], item["column"]) for item in report["anomalies"]["type_drift"]]
        self.assertEqual(drift, [(5, "k")])


class TestReport(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertTrue(all(items == [] for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([column["null_rate"] for column in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([column["name"] for column in report["columns"]], ["a", "b"])
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["delimiter"], ",")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "b,a,b\n1,x,2024-01-01\n2,,true\n3,y\n"
        first = profile_csv(text)
        self.assertEqual(json.loads(json.dumps(first)), first)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(profile_csv(text), sort_keys=True))
        self.assertEqual([column["name"] for column in first["columns"]], ["b", "a", "b"])

    def test_rejects_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
