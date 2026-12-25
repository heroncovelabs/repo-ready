import json
import unittest

from repo_ready.csv_profiler_d25o3_027 import classify_value, profile_csv


def _kinds(report: dict, kind: str) -> list[dict]:
    return [anomaly for anomaly in report["anomalies"] if anomaly["kind"] == kind]


class TestClassifyValue(unittest.TestCase):
    def test_types(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-3.5e2"), "float")
        self.assertEqual(classify_value("True"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("nan"), "string")
        self.assertEqual(classify_value("hello"), "string")


class TestProfileCsv(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertEqual(report["anomalies"], [])

    def test_column_profiles(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,9.5,true,2024-01-05,ann\n"
            "2,10,false,2023-12-31,bob\n"
            "3,,TRUE,2024-03-01,ann\n"
        )
        report = profile_csv(text, delimiter=",")
        columns = {c["name"]: c for c in report["columns"]}
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])
        self.assertEqual(columns["id"]["type"], "int")
        self.assertEqual((columns["id"]["min"], columns["id"]["max"]), (1, 3))
        self.assertEqual(columns["price"]["type"], "float")
        self.assertEqual((columns["price"]["min"], columns["price"]["max"]), (9.5, 10.0))
        self.assertEqual(columns["price"]["null_count"], 1)
        self.assertEqual(columns["price"]["null_rate"], 0.3333)
        self.assertEqual(columns["active"]["type"], "bool")
        self.assertEqual((columns["active"]["min"], columns["active"]["max"]), (False, True))
        self.assertEqual(columns["joined"]["type"], "iso_date")
        self.assertEqual(columns["joined"]["min"], "2023-12-31")
        self.assertEqual(columns["joined"]["max"], "2024-03-01")
        self.assertEqual(columns["name"]["type"], "string")
        self.assertEqual(columns["name"]["distinct"], 2)
        self.assertEqual(report["anomalies"], [])

    def test_mixed_types_report_type_drift(self) -> None:
        text = "qty,when\n1,2024-01-01\n2,2024-01-02\nlots,2024-13-01\n4,2024-01-04\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual(report["columns"][1]["type"], "iso_date")
        self.assertEqual(
            _kinds(report, "type_drift"),
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "column": "qty",
                    "index": 0,
                    "expected": "int",
                    "actual": "string",
                    "value": "lots",
                },
                {
                    "kind": "type_drift",
                    "line": 4,
                    "column": "when",
                    "index": 1,
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "2024-13-01",
                },
            ],
        )

    def test_ragged_rows_with_line_numbers(self) -> None:
        text = "a,b,c\n1,2,3\n\n4,5\n6,7,8,9\n"
        report = profile_csv(text, delimiter=",")
        self.assertEqual(
            _kinds(report, "ragged_row"),
            [
                {"kind": "ragged_row", "line": 4, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_multiline_field_keeps_start_line(self) -> None:
        text = 'a,b\n1,"x\ny"\n2\n'
        report = profile_csv(text, delimiter=",")
        self.assertEqual(_kinds(report, "ragged_row")[0]["line"], 4)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id\n1,a,2\n", delimiter=",")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            _kinds(report, "duplicate_header"),
            [{"kind": "duplicate_header", "line": 2, "column": "id", "indices": [0, 2]}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])

    def test_high_null_column(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n"
        report = profile_csv(text, delimiter=",", null_threshold=0.6)
        self.assertEqual(
            _kinds(report, "high_null"),
            [{"kind": "high_null", "column": "b", "index": 1, "null_rate": 0.6667, "lines": [2, 3]}],
        )

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])

    def test_report_is_deterministic_json(self) -> None:
        text = "x,x,y\n1,2024-01-01,\nfoo,2\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
