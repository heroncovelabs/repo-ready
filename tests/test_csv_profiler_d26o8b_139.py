import json
import unittest

from repo_ready.csv_profiler_d26o8b_139 import profile_csv


def kinds(report: dict, kind: str) -> list[dict]:
    return [item for item in report["anomalies"] if item["kind"] == kind]


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_column_types_and_bounds(self) -> None:
        text = "id,price,active,joined,name\n1,2.5,true,2024-01-31,bob\n3,4,No,2023-12-01,amy\n2,-1e2,yes,2024-02-29,bob\n"
        report = profile_csv(text)
        columns = {column["name"]: column for column in report["columns"]}
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([column["name"] for column in report["columns"]], report["header"])
        self.assertEqual(
            columns["id"],
            {
                "index": 0,
                "name": "id",
                "type": "int",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 3,
                "min": 1,
                "max": 3,
            },
        )
        self.assertEqual((columns["price"]["type"], columns["price"]["min"], columns["price"]["max"]), ("float", -100.0, 4.0))
        self.assertEqual((columns["active"]["type"], columns["active"]["min"], columns["active"]["max"]), ("bool", False, True))
        self.assertEqual(columns["name"]["type"], "string")
        self.assertEqual(columns["name"]["distinct_count"], 2)
        self.assertEqual((columns["name"]["min"], columns["name"]["max"]), ("amy", "bob"))
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-11-15\n2024-02-30\n2024-01-01\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-11-15", "2024-03-01"))
        self.assertEqual(
            kinds(report, "type_drift"),
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "column": "day",
                    "index": 0,
                    "value": "2024-02-30",
                    "expected": "iso_date",
                    "actual": "string",
                }
            ],
        )

    def test_mixed_types_report_drift_rows(self) -> None:
        report = profile_csv("qty\n1\n2\nmany\n3\n4.5\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "float")
        self.assertEqual((column["min"], column["max"]), (1.0, 4.5))
        drift = kinds(report, "type_drift")
        self.assertEqual([(item["line"], item["value"], item["actual"]) for item in drift], [(4, "many", "string")])

    def test_mixed_types_without_majority_is_string(self) -> None:
        report = profile_csv("v\n1\nx\ntrue\n")
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(kinds(report, "type_drift"), [])

    def test_ragged_rows_use_record_start_lines(self) -> None:
        text = 'a,b,c\n1,2,3\n\n4,5\n"multi\nline",6,7,8\n9,10,11\n'
        report = profile_csv(text)
        self.assertEqual(
            kinds(report, "ragged_row"),
            [
                {"kind": "ragged_row", "line": 4, "index": -1, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 5, "index": -1, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id, name\n1,a,2,b\n")
        self.assertEqual(
            kinds(report, "duplicate_header"),
            [
                {"kind": "duplicate_header", "line": 1, "column": "id", "index": 2, "first_index": 0},
                {"kind": "duplicate_header", "line": 1, "column": " name", "index": 3, "first_index": 1},
            ],
        )
        self.assertEqual(len(report["columns"]), 4)

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,NA\n3,x\n4,null\n")
        self.assertEqual(report["columns"][1]["null_rate"], 0.75)
        self.assertEqual(
            kinds(report, "high_null"),
            [{"kind": "high_null", "line": 1, "column": "b", "index": 1, "null_rate": 0.75}],
        )
        self.assertEqual(kinds(profile_csv("a,b\n1,\n2,NA\n3,x\n4,null\n", null_threshold=0.8), "high_null"), [])

    def test_empty_inputs(self) -> None:
        empty = {"dialect": {"delimiter": ","}, "header": [], "row_count": 0, "columns": [], "anomalies": []}
        self.assertEqual(profile_csv(""), empty)
        self.assertEqual(profile_csv("\n\n"), empty)
        header_only = profile_csv("a,b\n")
        self.assertEqual(header_only["row_count"], 0)
        self.assertEqual(
            header_only["columns"][0],
            {
                "index": 0,
                "name": "a",
                "type": "string",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 0,
                "min": None,
                "max": None,
            },
        )
        self.assertEqual(header_only["anomalies"], [])

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual(report["header"], ["a", "b"])
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter="|")["columns"][1]["type"], "int")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,id,when\n1,x,2024-01-01\n2,y\nz,w,2024-01-02,extra\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        lines = [item["line"] for item in json.loads(first)["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
