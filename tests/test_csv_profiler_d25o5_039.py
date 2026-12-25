import json
import unittest

from repo_ready.csv_profiler_d25o5_039 import classify_value, profile_csv


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        cases = {
            "": "null",
            " NA ": "null",
            "null": "null",
            "True": "bool",
            "-12": "int",
            "3.5": "float",
            "1e3": "float",
            "nan": "string",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "hello": "string",
        }
        for value, kind in cases.items():
            with self.subTest(value=value):
                self.assertEqual(classify_value(value), kind)


class TestProfileCsv(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n  \n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["header_line"], None)
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertTrue(all(not v for v in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertEqual(report["columns"][0]["type"], "string")

    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,day,name\n"
            "1,2.5,true,2024-01-03,bob\n"
            "2,3,false,2023-12-31,alice\n"
            "3,,TRUE,2024-02-29,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["dialect"], {"delimiter": ","})
        self.assertEqual(report["row_count"], 3)
        columns = {c["name"]: c for c in report["columns"]}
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
        self.assertEqual(columns["price"]["type"], "float")
        self.assertEqual((columns["price"]["min"], columns["price"]["max"]), (2.5, 3.0))
        self.assertEqual(columns["price"]["null_rate"], 0.3333)
        self.assertEqual(columns["active"]["type"], "bool")
        self.assertEqual((columns["active"]["min"], columns["active"]["max"]), (False, True))
        self.assertEqual(columns["day"]["type"], "iso_date")
        self.assertEqual(
            (columns["day"]["min"], columns["day"]["max"]), ("2023-12-31", "2024-02-29")
        )
        self.assertEqual(columns["name"]["type"], "string")
        self.assertEqual(columns["name"]["distinct_count"], 2)
        self.assertEqual((columns["name"]["min"], columns["name"]["max"]), ("alice", "bob"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "v,w\n1,a\n2,b\n\nx,c\n4,2024-01-01\n"
        report = profile_csv(text)
        v, w = report["columns"]
        self.assertEqual(v["type"], "int")
        self.assertEqual((v["min"], v["max"]), (1, 4))
        self.assertEqual(w["type"], "string")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 5, "column": "v", "index": 0, "expected": "int",
                 "actual": "string", "value": "x"},
                {"line": 6, "column": "w", "index": 1, "expected": "string",
                 "actual": "iso_date", "value": "2024-01-01"},
            ],
        )

    def test_ragged_rows_and_high_null(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n10\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
                {"line": 5, "expected": 3, "actual": 1},
            ],
        )
        c = report["columns"][2]
        self.assertEqual((c["null_count"], c["null_rate"]), (2, 0.5))
        self.assertEqual(report["anomalies"]["high_null_columns"], [])
        strict = profile_csv(text, null_threshold=0.2)
        self.assertEqual(
            strict["anomalies"]["high_null_columns"],
            [
                {"column": "b", "index": 1, "null_rate": 0.25},
                {"column": "c", "index": 2, "null_rate": 0.5},
            ],
        )

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 2, "name": "id", "indexes": [0, 2]},
                {"line": 2, "name": "name", "indexes": [1, 3]},
            ],
        )
        self.assertEqual(report["header_line"], 2)
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])

    def test_multiline_quoted_record_line_numbers(self) -> None:
        text = 'n,note\n1,"two\nlines"\nbad,ok\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 4)

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])

    def test_deterministic_and_json_serializable(self) -> None:
        text = "z,a,m\n1,x,2024-05-01\n2.5,,true\n,y,\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        self.assertEqual(
            [c["name"] for c in json.loads(first)["columns"]], ["z", "a", "m"]
        )


if __name__ == "__main__":
    unittest.main()
