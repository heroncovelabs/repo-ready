import json
import unittest

from repo_ready.csv_profiler_d26o7c_015 import (
    infer_value_type,
    profile_csv,
    render_json,
)


def _column(report, name):
    return next(column for column in report["columns"] if column["name"] == name)


class TestInferValueType(unittest.TestCase):
    def test_scalar_types(self) -> None:
        expected = {
            "42": "int",
            "-7": "int",
            "3.5": "float",
            "1e3": "float",
            "TRUE": "bool",
            "false": "bool",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "hello": "string",
            "": None,
            " NA ": None,
            "null": None,
        }
        for value, kind in expected.items():
            with self.subTest(value=value):
                self.assertEqual(infer_value_type(value), kind)


class TestProfileColumns(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = (
            "id,score,active,name\n"
            "1,2.5,true,bob\n"
            "2,3,false,alice\n"
            "3,,true,carol\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["header"], ["id", "score", "active", "name"])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            _column(report, "id"),
            {
                "index": 1,
                "name": "id",
                "type": "int",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 3,
                "min": 1,
                "max": 3,
            },
        )
        score = _column(report, "score")
        self.assertEqual(score["type"], "float")
        self.assertEqual((score["min"], score["max"]), (2.5, 3.0))
        self.assertEqual(score["null_rate"], round(1 / 3, 6))
        active = _column(report, "active")
        self.assertEqual(active["type"], "bool")
        self.assertEqual((active["min"], active["max"]), (False, True))
        self.assertEqual(active["distinct_count"], 2)
        name = _column(report, "name")
        self.assertEqual(name["type"], "string")
        self.assertEqual((name["min"], name["max"]), ("alice", "carol"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_type_drift_reports_line_numbers(self) -> None:
        text = "qty,when\n1,2024-01-05\n2,oops\nmany,2024-03-01\n4,2023-12-31\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "qty")["type"], "int")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": 1,
                    "name": "qty",
                    "expected": "int",
                    "actual": "string",
                    "value": "many",
                },
                {
                    "line": 3,
                    "column": 2,
                    "name": "when",
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "oops",
                },
            ],
        )

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n2024-01-15\n"
        column = _column(profile_csv(text), "day")
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual(column["min"], "2023-12-31")
        self.assertEqual(column["max"], "2024-03-01")

    def test_columns_follow_header_order(self) -> None:
        report = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3])


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_line_numbers_skip_blank_and_multiline_records(self) -> None:
        text = 'a,b\n\n1,"two\nlines"\n3\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 5, "expected": 2, "actual": 1}],
        )

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,3\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "columns": [1, 3], "line": 1},
                {"name": "name", "columns": [2, 4], "line": 1},
            ],
        )
        self.assertEqual(len(report["columns"]), 5)

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": 2, "name": "b", "null_rate": round(2 / 3, 6)}],
        )
        strict = profile_csv(text, high_null_threshold=0.9)
        self.assertEqual(strict["anomalies"]["high_null_columns"], [])


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["header"], [])
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertTrue(all(v == [] for v in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(_column(report, "a")["null_rate"], 0.0)
        self.assertIsNone(_column(report, "a")["min"])
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["header"], ["a", "b"])

    def test_report_is_deterministic_json(self) -> None:
        text = "id,when,flag\n1,2024-01-01,true\n2.5,,maybe\n"
        first = render_json(profile_csv(text))
        self.assertEqual(first, render_json(profile_csv(text)))
        self.assertEqual(json.loads(first), profile_csv(text))


if __name__ == "__main__":
    unittest.main()
