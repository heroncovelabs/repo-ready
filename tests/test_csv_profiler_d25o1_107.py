"""Tests for repo_ready.csv_profiler_d25o1_107."""

from __future__ import annotations

import json
import unittest

from repo_ready.csv_profiler_d25o1_107 import profile_csv


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_basic_types_and_bounds(self) -> None:
        report = profile_csv(
            "id,score,active,joined,name\n"
            "1,2.5,true,2024-01-31,bob\n"
            "3,-1,False,2023-12-01,alice\n"
            "2,1e2,TRUE,2024-02-29,bob\n"
        )
        self.assertEqual(
            [(c["name"], c["type"]) for c in report["columns"]],
            [
                ("id", "int"),
                ("score", "float"),
                ("active", "bool"),
                ("joined", "iso_date"),
                ("name", "string"),
            ],
        )
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        self.assertEqual(
            (_column(report, "score")["min"], _column(report, "score")["max"]), (-1.0, 100.0)
        )
        self.assertEqual(
            (_column(report, "active")["min"], _column(report, "active")["max"]), (False, True)
        )
        self.assertEqual(_column(report, "name")["distinct_count"], 2)
        self.assertEqual(
            (_column(report, "name")["min"], _column(report, "name")["max"]), ("alice", "bob")
        )
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-11-15\n2024-02-29\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-11-15", "2024-03-01"))

    def test_invalid_calendar_date_is_string(self) -> None:
        report = profile_csv("day\n2023-02-30\n2023-13-01\n")
        self.assertEqual(report["columns"][0]["type"], "string")

    def test_nulls_and_null_rate(self) -> None:
        report = profile_csv("a,b\n1,x\n,y\nNULL,z\nn/a,w\n")
        column = _column(report, "a")
        self.assertEqual(column["type"], "int")
        self.assertEqual(column["null_count"], 3)
        self.assertEqual(column["null_rate"], 0.75)
        self.assertEqual(column["distinct_count"], 1)

    def test_all_null_column(self) -> None:
        report = profile_csv("a\n\"\"\nnull\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "string")
        self.assertIsNone(column["min"])
        self.assertIsNone(column["max"])


class TestMixedTypesAndDrift(unittest.TestCase):
    def test_type_drift_lines(self) -> None:
        report = profile_csv("qty,label\n1,a\n2,b\noops,c\n4,d\n2024-01-01,e\n")
        self.assertEqual(_column(report, "qty")["type"], "string")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "position": 1,
                    "column": "qty",
                    "expected": "int",
                    "actual": "string",
                    "value": "oops",
                },
                {
                    "line": 6,
                    "position": 1,
                    "column": "qty",
                    "expected": "int",
                    "actual": "iso_date",
                    "value": "2024-01-01",
                },
            ],
        )

    def test_int_and_float_mix_is_float_without_drift(self) -> None:
        report = profile_csv("v\n1\n2.5\n3\n")
        self.assertEqual(report["columns"][0]["type"], "float")
        self.assertEqual(report["columns"][0]["max"], 3.0)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_string_dominant_column_reports_no_drift(self) -> None:
        report = profile_csv("v\nalpha\n7\nbeta\n")
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_drift_line_follows_multiline_quoted_field(self) -> None:
        report = profile_csv('n,note\n1,"two\nlines"\nx,ok\n2,fine\n')
        self.assertEqual([d["line"] for d in report["anomalies"]["type_drift"]], [4])


class TestStructuralAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n")
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id, name,id,name ,x\n1,a,2,b,c\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 1, "column": "id", "positions": [1, 3]},
                {"line": 1, "column": "name", "positions": [2, 4]},
            ],
        )
        self.assertEqual(report["column_count"], 5)
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_header_line_after_leading_blank_lines(self) -> None:
        report = profile_csv("\n\na,b\n1,2\n1\n")
        self.assertEqual(report["header_line"], 3)
        self.assertEqual(report["anomalies"]["ragged_rows"][0]["line"], 5)

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"position": 2, "column": "b", "null_rate": 0.666667, "lines": [2, 3]}],
        )
        self.assertEqual(
            profile_csv("a,b\n1,\n2,\n3,x\n", null_threshold=0.9)["anomalies"]["high_null_columns"],
            [],
        )


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertTrue(all(items == [] for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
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


class TestDialectAndDeterminism(unittest.TestCase):
    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual(_column(report, "a")["type"], "int")

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "d,n,d\n2024-01-01,1\n,x,3\n2024-01-02,2,4\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            profile_csv("a", delimiter=",,")
        with self.assertRaises(ValueError):
            profile_csv("a", null_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
