import json
import unittest

from repo_ready.csv_profiler_d25o1_095 import profile_csv


def kinds(report: dict) -> list[str]:
    return [item["kind"] for item in report["anomalies"]]


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,day,label\n"
            "3,1.5,true,2024-01-31,b\n"
            "1,2,false,2023-12-01,a\n"
            "2,-0.5,TRUE,2024-02-29,a\n"
        )
        report = profile_csv(text)
        columns = report["columns"]
        self.assertEqual(
            [(c["name"], c["type"]) for c in columns],
            [
                ("id", "int"),
                ("price", "float"),
                ("active", "bool"),
                ("day", "iso_date"),
                ("label", "string"),
            ],
        )
        self.assertEqual((columns[0]["min"], columns[0]["max"]), (1, 3))
        self.assertEqual((columns[1]["min"], columns[1]["max"]), (-0.5, 2.0))
        self.assertEqual((columns[2]["min"], columns[2]["max"]), (False, True))
        self.assertEqual(
            (columns[3]["min"], columns[3]["max"]), ("2023-12-01", "2024-02-29")
        )
        self.assertEqual((columns[4]["min"], columns[4]["max"]), ("a", "b"))
        self.assertEqual(columns[4]["distinct_count"], 2)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])

    def test_invalid_iso_date_is_string(self) -> None:
        report = profile_csv("day\n2024-02-30\n2024-13-01\n")
        self.assertEqual(report["columns"][0]["type"], "string")

    def test_mixed_types_report_type_drift(self) -> None:
        text = "n,flag\n1,true\n2,false\nabc,true\n4,2024-01-01\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual(report["columns"][0]["max"], 4)
        self.assertEqual(
            report["anomalies"],
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "column": "n",
                    "position": 1,
                    "expected": "int",
                    "actual": "string",
                    "value": "abc",
                },
                {
                    "kind": "type_drift",
                    "line": 5,
                    "column": "flag",
                    "position": 2,
                    "expected": "bool",
                    "actual": "iso_date",
                    "value": "2024-01-01",
                },
            ],
        )

    def test_nulls_and_high_null_column(self) -> None:
        text = "a,b\n1,\n2,NA\n,x\n4,null\n"
        report = profile_csv(text)
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"]), (1, 0.25))
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(
            report["anomalies"],
            [
                {
                    "kind": "high_null_column",
                    "column": "b",
                    "position": 2,
                    "null_rate": 0.75,
                    "lines": [2, 3, 5],
                }
            ],
        )

    def test_ragged_rows_with_exact_lines(self) -> None:
        text = 'a,b\n1,2\n\n3\n"x\ny",5,6\n7,8\n'
        report = profile_csv(text, null_threshold=1.0)
        ragged = [i for i in report["anomalies"] if i["kind"] == "ragged_row"]
        self.assertEqual(
            ragged,
            [
                {"kind": "ragged_row", "line": 4, "expected_fields": 2, "actual_fields": 1},
                {"kind": "ragged_row", "line": 5, "expected_fields": 2, "actual_fields": 3},
            ],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(report["columns"][1]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            report["anomalies"],
            [
                {"kind": "duplicate_header", "line": 1, "column": "id", "positions": [1, 3]},
                {"kind": "duplicate_header", "line": 1, "column": "name", "positions": [2, 4]},
            ],
        )
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4, 5])
        self.assertEqual(report["columns"][2]["min"], 2)

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["row_count"], 0)

    def test_header_only(self) -> None:
        report = profile_csv("\na,b\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(report["columns"][0]["type"], None)
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertEqual(report["anomalies"], [])

    def test_detects_delimiter(self) -> None:
        report = profile_csv("a;b;c\n1;2;3\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual(len(report["columns"]), 3)
        tab = profile_csv("a\tb\n1\t2\n")
        self.assertEqual(tab["dialect"], {"delimiter": "\t"})

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,a\n1,x,2024-01-01\n2.5\n,y,z\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        self.assertEqual(
            [c["name"] for c in json.loads(first)["columns"]], ["z", "a", "a"]
        )


if __name__ == "__main__":
    unittest.main()
