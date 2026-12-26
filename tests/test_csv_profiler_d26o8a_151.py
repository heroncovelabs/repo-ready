import json
import unittest

from repo_ready.csv_profiler_d26o8a_151 import classify_value, profile_csv


class ClassifyValueTestCase(unittest.TestCase):
    def test_types(self) -> None:
        cases = {
            "": "null",
            " N/A ": "null",
            "NULL": "null",
            "True": "bool",
            "-42": "int",
            "3.5": "float",
            "1e3": "float",
            ".5": "float",
            "1e400": "string",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "2024/01/01": "string",
            "hello": "string",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(classify_value(value), expected)


class ProfileCsvTestCase(unittest.TestCase):
    def column(self, report: dict, name: str) -> dict:
        return next(column for column in report["columns"] if column["name"] == name)

    def test_empty_input(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["header"], [])
                self.assertIsNone(report["header_line"])
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(
                    report["anomalies"],
                    {"ragged_rows": [], "duplicate_headers": [], "high_null_columns": [], "type_drift": []},
                )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([column["type"] for column in report["columns"]], ["string", "string"])
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_column_profiles(self) -> None:
        text = "id,score,active,joined,name\n1,2.5,true,2024-01-05,bob\n2,3,false,2023-12-31,alice\n3,,TRUE,2024-03-01,bob\n"
        report = profile_csv(text)
        self.assertEqual(report["header"], ["id", "score", "active", "joined", "name"])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            report["columns"][0],
            {
                "position": 1,
                "name": "id",
                "type": "int",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 3,
                "min": 1,
                "max": 3,
            },
        )
        score = self.column(report, "score")
        self.assertEqual((score["type"], score["min"], score["max"]), ("float", 2.5, 3.0))
        self.assertEqual((score["null_count"], score["null_rate"]), (1, 0.3333))
        active = self.column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        name = self.column(report, "name")
        self.assertEqual((name["type"], name["distinct_count"], name["min"], name["max"]), ("string", 2, "alice", "bob"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-12-31\n2024-02-29\n2024-02-30\n")
        day = self.column(report, "day")
        self.assertEqual((day["type"], day["min"], day["max"]), ("iso_date", "2023-12-31", "2024-03-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 5,
                    "position": 1,
                    "column": "day",
                    "value": "2024-02-30",
                    "expected": "iso_date",
                    "actual": "string",
                }
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,label\n1,a\n2,b\n\noops,c\n4,7\n5,d\n"
        report = profile_csv(text)
        self.assertEqual(self.column(report, "qty")["type"], "int")
        self.assertEqual(self.column(report, "qty")["min"], 1)
        self.assertEqual(self.column(report, "qty")["max"], 5)
        drift = [(item["line"], item["column"], item["actual"]) for item in report["anomalies"]["type_drift"]]
        self.assertEqual(drift, [(5, "qty", "string"), (6, "label", "int")])

    def test_mixed_int_and_float_is_float(self) -> None:
        report = profile_csv("x\n1\n2.5\n-3\n")
        x = self.column(report, "x")
        self.assertEqual((x["type"], x["min"], x["max"]), ("float", -3.0, 2.5))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_tie_prefers_more_general_type(self) -> None:
        report = profile_csv("x\n1\nabc\n")
        self.assertEqual(self.column(report, "x")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 2)

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}, {"line": 4, "expected": 3, "actual": 4}],
        )
        c = self.column(report, "c")
        self.assertEqual((c["null_count"], c["max"]), (1, 8))

    def test_line_numbers_follow_multiline_fields(self) -> None:
        text = 'note,n\n"line one\nline two",1\nplain,x\nlast,3\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 4)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name, id,name,id\n1,a,2,b,3\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 2, "name": "id", "positions": [1, 3, 5]},
                {"line": 2, "name": "name", "positions": [2, 4]},
            ],
        )
        self.assertEqual([column["position"] for column in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_columns(self) -> None:
        text = "a,b,c\n1,,\n2,x,NA\n3,,null\n4,y,\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"position": 2, "column": "b", "null_rate": 0.5}, {"position": 3, "column": "c", "null_rate": 1.0}],
        )
        self.assertEqual(self.column(report, "c")["type"], "string")
        self.assertIsNone(self.column(report, "c")["min"])
        strict = profile_csv(text, null_threshold=0.75)
        self.assertEqual([item["column"] for item in strict["anomalies"]["high_null_columns"]], ["c"])

    def test_delimiter_sniffing_and_override(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n3;4\n")["dialect"], {"delimiter": ";"})
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["header"], ["a", "b"])
        self.assertEqual(profile_csv("single\nvalue\n")["dialect"], {"delimiter": ","})
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter="|")["header"], ["a", "b"])

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter=",,")
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,m\n3,x,2024-01-01\n1,,2024-01-02\nbad,y\n"
        first = profile_csv(text)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(profile_csv(text), sort_keys=True))
        self.assertEqual([column["name"] for column in first["columns"]], ["z", "a", "m"])
        self.assertEqual(json.loads(json.dumps(first)), first)


if __name__ == "__main__":
    unittest.main()
