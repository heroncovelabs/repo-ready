import json
import unittest

from repo_ready.csv_profiler_d25o1_146 import classify_value, profile_csv


def _kinds(report: dict, kind: str) -> list[dict]:
    return [a for a in report["anomalies"] if a["kind"] == kind]


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        cases = {
            "42": "int",
            "-7": "int",
            "3.5": "float",
            "1e3": "float",
            ".5": "float",
            "TRUE": "bool",
            "false": "bool",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "nan": "string",
            "hello": "string",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(classify_value(value), expected)


class TestProfileCsv(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n  \n"):
            with self.subTest(text=text):
                self.assertEqual(
                    profile_csv(text),
                    {
                        "dialect": {"delimiter": ","},
                        "header_line": None,
                        "row_count": 0,
                        "columns": [],
                        "anomalies": [],
                    },
                )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            report["columns"][0],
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
        self.assertEqual(report["anomalies"], [])

    def test_column_types_and_bounds(self) -> None:
        text = (
            "id,price,active,day,name\n"
            "3,1.5,true,2024-01-31,bob\n"
            "1,2,false,2023-12-01,alice\n"
            "2,-0.25,TRUE,2024-06-15,bob\n"
        )
        report = profile_csv(text)
        cols = {c["name"]: c for c in report["columns"]}
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "day", "name"])
        self.assertEqual(cols["id"]["type"], "int")
        self.assertEqual((cols["id"]["min"], cols["id"]["max"]), (1, 3))
        self.assertEqual(cols["price"]["type"], "float")
        self.assertEqual((cols["price"]["min"], cols["price"]["max"]), (-0.25, 2.0))
        self.assertEqual(cols["active"]["type"], "bool")
        self.assertEqual((cols["active"]["min"], cols["active"]["max"]), (False, True))
        self.assertEqual(cols["day"]["type"], "iso_date")
        self.assertEqual((cols["day"]["min"], cols["day"]["max"]), ("2023-12-01", "2024-06-15"))
        self.assertEqual(cols["name"]["type"], "string")
        self.assertEqual(cols["name"]["distinct_count"], 2)
        self.assertEqual((cols["name"]["min"], cols["name"]["max"]), ("alice", "bob"))
        self.assertEqual(report["anomalies"], [])

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,when\n1,2024-01-01\n2,2024-01-02\noops,yesterday\n4,2024-01-04\n"
        report = profile_csv(text)
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "iso_date"])
        self.assertEqual(report["columns"][0]["min"], 1)
        self.assertEqual(report["columns"][0]["max"], 4)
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
                    "value": "oops",
                },
                {
                    "kind": "type_drift",
                    "line": 4,
                    "column": "when",
                    "index": 1,
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "yesterday",
                },
            ],
        )

    def test_ints_widen_to_float(self) -> None:
        report = profile_csv("x\n1\n2.5\n3\n")
        col = report["columns"][0]
        self.assertEqual(col["type"], "float")
        self.assertEqual((col["min"], col["max"]), (1.0, 3.0))
        self.assertEqual(report["anomalies"], [])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            _kinds(report, "ragged_row"),
            [
                {"kind": "ragged_row", "line": 3, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_line_numbers_skip_blanks_and_multiline_fields(self) -> None:
        text = '\nname,n\n"multi\nline",1\n\nx,2\ny\n'
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(_kinds(report, "ragged_row"), [{"kind": "ragged_row", "line": 7, "expected": 2, "actual": 1}])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            _kinds(report, "duplicate_header"),
            [
                {"kind": "duplicate_header", "line": 1, "column": "id", "indices": [0, 2]},
                {"kind": "duplicate_header", "line": 1, "column": "name", "indices": [1, 3]},
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n4,n/a\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][1]["null_rate"], 0.75)
        self.assertEqual(
            _kinds(report, "high_null"),
            [{"kind": "high_null", "column": "b", "index": 1, "null_rate": 0.75, "lines": [2, 3, 5]}],
        )
        self.assertEqual(_kinds(profile_csv(text, null_threshold=0.8), "high_null"), [])

    def test_delimiter_detection(self) -> None:
        report = profile_csv("a;b\n1;2\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"], {"delimiter": "\t"})

    def test_deterministic_and_json_serializable(self) -> None:
        text = "id,id,v\n1,2,2024-01-01\nx,3\n4,5,,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        kinds = [a["kind"] for a in json.loads(first)["anomalies"]]
        self.assertEqual(kinds, ["duplicate_header", "ragged_row", "type_drift", "ragged_row", "high_null"])


if __name__ == "__main__":
    unittest.main()
