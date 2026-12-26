import json
import unittest

from repo_ready.csv_profiler_d26o8a_051 import classify_value, profile_csv


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-3.5"), "float")
        self.assertEqual(classify_value("1e3"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("1e999"), "string")
        self.assertEqual(classify_value("hello"), "string")
        self.assertIsNone(classify_value(""))
        self.assertIsNone(classify_value("NULL"))


class TestProfileCsv(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n", "  \n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(
                report["anomalies"],
                {
                    "ragged_rows": [],
                    "duplicate_headers": [],
                    "high_null_columns": [],
                    "type_drift": [],
                },
            )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["column_count"], 2)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_mixed_types(self) -> None:
        text = (
            "id,score,active,name\n"
            "1,1.5,true,ann\n"
            "2,2,false,bob\n"
            "3,x,TRUE,ann\n"
            "4,0.25,false,\n"
        )
        report = profile_csv(text)
        by_name = {c["name"]: c for c in report["columns"]}
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "score", "active", "name"])

        self.assertEqual(by_name["id"]["type"], "int")
        self.assertEqual((by_name["id"]["min"], by_name["id"]["max"]), (1, 4))
        self.assertEqual(by_name["id"]["distinct_count"], 4)

        score = by_name["score"]
        self.assertEqual(score["type"], "float")
        self.assertEqual((score["min"], score["max"]), (0.25, 2.0))
        self.assertEqual(score["type_counts"], {"float": 2, "int": 1, "string": 1})

        self.assertEqual(by_name["active"]["type"], "bool")
        self.assertEqual((by_name["active"]["min"], by_name["active"]["max"]), (False, True))

        name = by_name["name"]
        self.assertEqual(name["type"], "string")
        self.assertEqual(name["null_count"], 1)
        self.assertEqual(name["null_rate"], 0.25)
        self.assertEqual(name["distinct_count"], 2)
        self.assertEqual((name["min"], name["max"]), ("ann", "bob"))

        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": 2,
                    "name": "score",
                    "value": "x",
                    "expected": "float",
                    "found": "string",
                }
            ],
        )

    def test_no_majority_is_string_without_drift(self) -> None:
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n\n2024-01-15\nsoon\n2024-02-01\n"
        report = profile_csv(text)
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-12-31", "2024-03-01"))
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["value"]) for d in drift], [(6, "soon")])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n10,11,12\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "found": 2},
                {"line": 4, "expected": 3, "found": 4},
            ],
        )
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_line_numbers_with_multiline_quoted_field(self) -> None:
        text = 'a,b\n1,"two\nlines"\n3\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "found": 1}]
        )

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 1, "columns": [1, 3]},
                {"name": "name", "line": 1, "columns": [2, 4]},
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n4,\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": 2, "name": "b", "null_rate": 0.75, "null_lines": [2, 3, 5]}],
        )
        strict = profile_csv(text, null_threshold=0.8)
        self.assertEqual(strict["anomalies"]["high_null_columns"], [])

    def test_dialect_detection(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["column_count"], 2)
        explicit = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(explicit["dialect"], {"delimiter": "|", "quotechar": '"'})

    def test_deterministic_and_json_serializable(self) -> None:
        text = "n,d,f\n1,2024-01-01,true\n,2024-01-02,false\n3,bad,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first)["columns"][0]["name"], "n")


if __name__ == "__main__":
    unittest.main()
