import json
import unittest

from repo_ready.csv_profiler_d24e1_121 import infer_value_type, profile_csv


class TestInferValueType(unittest.TestCase):
    def test_value_types(self) -> None:
        cases = {
            "": "null",
            " NA ": "null",
            "null": "null",
            "TRUE": "bool",
            "false": "bool",
            "-42": "int",
            "3.5": "float",
            "1e3": "float",
            ".5": "float",
            "2024-02-29": "iso_date",
            "2023-02-30": "string",
            "2024-1-5": "string",
            "inf": "string",
            "hello": "string",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(infer_value_type(value), expected)


class TestProfileCsv(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(
                    report,
                    {
                        "dialect": {"delimiter": ","},
                        "header_line": None,
                        "row_count": 0,
                        "column_count": 0,
                        "columns": [],
                        "anomalies": {
                            "duplicate_headers": [],
                            "ragged_rows": [],
                            "high_null_columns": [],
                            "type_drift": [],
                        },
                    },
                )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            report["columns"][0],
            {
                "position": 1,
                "name": "a",
                "type": "string",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 0,
                "min": None,
                "max": None,
            },
        )
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_column_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "3,1.5,true,2024-03-01,bob\n"
            "1,2,false,2023-12-31,alice\n"
            "2,-0.5,TRUE,2024-01-15,bob\n"
        )
        report = profile_csv(text)
        columns = {c["name"]: c for c in report["columns"]}
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "joined", "name"])
        self.assertEqual(
            {name: c["type"] for name, c in columns.items()},
            {"id": "int", "price": "float", "active": "bool", "joined": "iso_date", "name": "string"},
        )
        self.assertEqual((columns["id"]["min"], columns["id"]["max"]), (1, 3))
        self.assertEqual((columns["price"]["min"], columns["price"]["max"]), (-0.5, 2.0))
        self.assertEqual((columns["active"]["min"], columns["active"]["max"]), (False, True))
        self.assertEqual((columns["joined"]["min"], columns["joined"]["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual((columns["name"]["min"], columns["name"]["max"]), ("alice", "bob"))
        self.assertEqual(columns["name"]["distinct_count"], 2)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_mixed_types_report_drift(self) -> None:
        text = "qty,note\n1,a\n2,b\noops,c\n4,2024-01-01\n"
        report = profile_csv(text)
        qty = report["columns"][0]
        self.assertEqual(qty["type"], "int")
        self.assertEqual((qty["min"], qty["max"]), (1, 4))
        self.assertEqual(qty["distinct_count"], 4)
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 4, "position": 1, "name": "qty", "value": "oops", "expected": "int", "actual": "string"},
                {
                    "line": 5,
                    "position": 2,
                    "name": "note",
                    "value": "2024-01-01",
                    "expected": "string",
                    "actual": "iso_date",
                },
            ],
        )

    def test_type_tie_breaks_by_type_order(self) -> None:
        report = profile_csv("x\nabc\n7\n")
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 2)

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected_fields": 3, "actual_fields": 2},
                {"line": 5, "expected_fields": 3, "actual_fields": 4},
            ],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["columns"][2]["null_count"], 1)
        self.assertEqual((report["columns"][2]["min"], report["columns"][2]["max"]), (3, 8))

    def test_line_numbers_account_for_multiline_fields(self) -> None:
        text = 'id,text\n1,"line one\nline two"\nx,ok\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 4)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name, id,name,id\n1,a,2,b,3\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 2, "positions": [1, 3, 5]},
                {"name": "name", "line": 2, "positions": [2, 4]},
            ],
        )
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n4,n/a\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"position": 2, "name": "b", "null_rate": 0.75, "lines": [2, 3, 5]}],
        )
        self.assertEqual(profile_csv(text, null_threshold=0.8)["anomalies"]["high_null_columns"], [])

    def test_delimiter_detection(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n")["dialect"], {"delimiter": ";"})
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"], {"delimiter": "\t"})
        self.assertEqual(profile_csv("a|b\n1|2\n")["dialect"], {"delimiter": "|"})
        self.assertEqual(profile_csv("only\n1\n")["dialect"], {"delimiter": ","})
        self.assertEqual(profile_csv("a;b\n", delimiter=",")["column_count"], 1)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "d,v\r\n2024-01-01,1\r\n,x\r\n2024-02-01,\r\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        self.assertEqual(json.loads(first)["columns"][0]["type"], "iso_date")


if __name__ == "__main__":
    unittest.main()
