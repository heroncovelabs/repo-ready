import json
import unittest

from repo_ready.csv_profiler_d25o2_051 import infer_kind, profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class InferKindTest(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(infer_kind("-42"), "int")
        self.assertEqual(infer_kind("3.5"), "float")
        self.assertEqual(infer_kind("1e3"), "float")
        self.assertEqual(infer_kind("TRUE"), "bool")
        self.assertEqual(infer_kind("2024-02-29"), "iso_date")
        self.assertEqual(infer_kind("2023-02-29"), "string")
        self.assertEqual(infer_kind("nan"), "string")
        self.assertEqual(infer_kind("hello"), "string")
        self.assertIsNone(infer_kind(" "))
        self.assertIsNone(infer_kind("N/A"))


class ProfileCsvTest(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = (
            "id,price,active,name\n"
            "1,2.5,true,alice\n"
            "2,3,false,bob\n"
            "3,10.25,TRUE,alice\n"
        )
        report = profile_csv(text)
        self.assertEqual([col["name"] for col in report["columns"]], ["id", "price", "active", "name"])
        self.assertEqual([col["type"] for col in report["columns"]], ["int", "float", "bool", "string"])
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        self.assertEqual((column(report, "price")["min"], column(report, "price")["max"]), (2.5, 10.25))
        self.assertEqual((column(report, "active")["min"], column(report, "active")["max"]), (False, True))
        self.assertEqual(column(report, "name")["distinct_count"], 2)
        self.assertEqual((column(report, "name")["min"], column(report, "name")["max"]), ("alice", "bob"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_type_drift_reports_exact_lines(self) -> None:
        text = "id,qty\n1,5\n2,oops\n\n3,7\nx,8\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "qty")["type"], "int")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 3, "column": 1, "name": "qty", "expected": "int", "actual": "string", "value": "oops"},
                {"line": 6, "column": 0, "name": "id", "expected": "int", "actual": "string", "value": "x"},
            ],
        )
        self.assertEqual((column(report, "qty")["min"], column(report, "qty")["max"]), (5, 8))

    def test_ragged_rows(self) -> None:
        text = 'a,b,c\n1,2,3\n4,5\n"multi\nline",7,8,9\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}, {"line": 4, "expected": 3, "actual": 4}],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)
        self.assertEqual(report["row_count"], 3)

    def test_duplicate_headers(self) -> None:
        text = "\nid,name,id, name\n1,a,2,b\n"
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "columns": [0, 2], "line": 2},
                {"name": "name", "columns": [1, 3], "line": 2},
            ],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [0, 1, 2, 3])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n"
        report = profile_csv(text, null_threshold=0.5)
        self.assertEqual(column(report, "b")["null_rate"], 0.666667)
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": 1, "name": "b", "null_rate": 0.666667}],
        )

    def test_all_null_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        col = column(report, "b")
        self.assertEqual((col["type"], col["min"], col["max"], col["distinct_count"]), ("string", None, None, 0))

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "  \n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])
            self.assertTrue(all(not items for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([col["null_rate"] for col in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n2024-13-01\n\n2024-01-15\n"
        report = profile_csv(text)
        col = column(report, "day")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [{"line": 4, "column": 0, "name": "day", "expected": "iso_date", "actual": "string", "value": "2024-13-01"}],
        )

    def test_dialect_sniffing(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b"])
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter="|")["dialect"], {"delimiter": "|"})

    def test_crlf_line_numbers(self) -> None:
        report = profile_csv("a,b\r\n1,2\r\n3\r\n")
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 3, "expected": 2, "actual": 1}])

    def test_deterministic_and_json_serializable(self) -> None:
        text = "id,when,score\n1,2024-01-01,1.5\n2,,abc\n3,2024-02-01\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first)["columns"][1]["type"], "iso_date")


if __name__ == "__main__":
    unittest.main()
