"""Tests for the CSV dialect/schema profiler and anomaly detector."""

import json
import unittest

from repo_ready.csv_profiler_d25o3_051 import profile_csv


def column(text, position=1, **kwargs):
    return profile_csv(text, **kwargs)["columns"][position - 1]


def anomalies(text, kind, **kwargs):
    return profile_csv(text, **kwargs)["anomalies"][kind]


class TestTypes(unittest.TestCase):
    def test_every_type_with_bounds(self) -> None:
        text = (
            "i,f,b,d,s\n"
            "10,1.5,true,2024-02-29,pear\n"
            "9,-2e1,FALSE,2023-12-31,apple\n"
            "-3,4,true,2024-01-01,pear\n"
        )
        report = profile_csv(text)
        summary = [
            (c["name"], c["type"], c["distinct_count"], c["min"], c["max"])
            for c in report["columns"]
        ]
        self.assertEqual(
            summary,
            [
                ("i", "int", 3, -3, 10),
                ("f", "float", 3, -20.0, 4.0),
                ("b", "bool", 2, False, True),
                ("d", "iso_date", 3, "2023-12-31", "2024-02-29"),
                ("s", "string", 2, "apple", "pear"),
            ],
        )
        self.assertIsInstance(report["columns"][1]["max"], float)
        self.assertTrue(report["ok"])

    def test_invalid_dates_and_datetimes_are_strings(self) -> None:
        for cell in ("2023-02-29", "2024-13-01", "20240101", "2024-01-01T00:00:00"):
            with self.subTest(cell=cell):
                self.assertNotEqual(column(f"d\n{cell}\n")["type"], "iso_date")
        self.assertEqual(column("d\n2023-02-29\n")["type"], "string")

    def test_identifiers_and_non_finite_numbers_are_strings(self) -> None:
        for cell in ("007", "inf", "1e999", "9" * 5000, "1_000", "\u0661"):
            with self.subTest(cell=cell[:10]):
                self.assertEqual(column(f"n\n{cell}\n")["type"], "string")

    def test_large_integers_are_exact(self) -> None:
        self.assertEqual(column("n\n9007199254740993\n")["max"], 9007199254740993)

    def test_mixed_types_without_majority_are_strings(self) -> None:
        text = "m\n1\ntrue\n2024-01-01\nx\n"
        profile = column(text)
        self.assertEqual(profile["type"], "string")
        self.assertEqual(
            profile["type_counts"],
            {"int": 1, "float": 0, "bool": 1, "iso_date": 1, "string": 1},
        )
        self.assertEqual((profile["min"], profile["max"]), ("1", "x"))
        self.assertEqual(anomalies(text, "type_drift_rows"), [])

    def test_null_rate_and_distinct_count_ignore_nulls(self) -> None:
        profile = column("a,b\n1,x\n,x\nNULL,x\n1,x\n")
        self.assertEqual(profile["type"], "int")
        self.assertEqual(profile["null_count"], 2)
        self.assertEqual(profile["null_rate"], 0.5)
        self.assertEqual(profile["distinct_count"], 1)

    def test_all_null_column(self) -> None:
        profile = column('a\n""\nn/a\n')
        self.assertEqual((profile["type"], profile["null_rate"]), ("string", 1.0))
        self.assertIsNone(profile["min"])
        self.assertIsNone(profile["max"])


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        text = "a,b\n1,2\n3\n4,5,6\n"
        self.assertEqual(
            anomalies(text, "ragged_rows"),
            [
                {"line": 3, "expected": 2, "actual": 1},
                {"line": 4, "expected": 2, "actual": 3},
            ],
        )
        self.assertEqual(column(text, 2)["null_count"], 1)
        self.assertEqual(profile_csv(text)["column_count"], 2)

    def test_line_numbers_survive_multiline_cells_and_blank_lines(self) -> None:
        for newline in ("\n", "\r\n", "\r"):
            with self.subTest(newline=newline):
                text = newline.join(["", "a,b", '"x', 'y",1', "", "z", "w,2", ""])
                report = profile_csv(text)
                self.assertEqual(report["header_line"], 2)
                self.assertEqual(report["blank_lines"], [1, 5])
                self.assertEqual(report["row_count"], 3)
                self.assertEqual(
                    report["anomalies"]["ragged_rows"],
                    [{"line": 6, "expected": 2, "actual": 1}],
                )
                self.assertEqual(report["dialect"]["line_terminator"], newline)

    def test_record_is_reported_at_its_first_line(self) -> None:
        text = 'a,b\n"x\ny",1,2\n'
        self.assertEqual(anomalies(text, "ragged_rows")[0]["line"], 2)

    def test_duplicate_headers(self) -> None:
        text = "\nid,name, id ,ID,name,id\n1,2,3,4,5,6\n"
        self.assertEqual(
            anomalies(text, "duplicate_headers"),
            [
                {"line": 2, "name": "id", "columns": [1, 3, 6]},
                {"line": 2, "name": "name", "columns": [2, 5]},
            ],
        )
        self.assertEqual(
            [c["max"] for c in profile_csv(text)["columns"]], [1, 2, 3, 4, 5, 6]
        )

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,x\n3,\n4\n"
        self.assertEqual(
            anomalies(text, "high_null_columns"),
            [
                {
                    "line": 1,
                    "column": 2,
                    "name": "b",
                    "null_rate": 0.75,
                    "null_lines": [2, 4, 5],
                }
            ],
        )
        self.assertEqual(
            len(anomalies(text, "high_null_columns", high_null_threshold=0.75)), 1
        )
        self.assertEqual(
            anomalies(text, "high_null_columns", high_null_threshold=0.76), []
        )

    def test_type_drift_rows_sorted_by_line_then_column(self) -> None:
        text = (
            "n,d\n"
            "1,2024-01-01\n"
            "2,soon\n"
            "oops,7\n"
            "3,2024-01-02\n"
            "4,2024-01-03\n"
        )
        report = profile_csv(text)
        found = [
            (d["line"], d["column"], d["name"], d["expected"], d["actual"], d["value"])
            for d in report["anomalies"]["type_drift_rows"]
        ]
        self.assertEqual(
            found,
            [
                (3, 2, "d", "iso_date", "string", "soon"),
                (4, 1, "n", "int", "string", "oops"),
                (4, 2, "d", "iso_date", "int", "7"),
            ],
        )
        self.assertEqual((report["columns"][0]["min"], report["columns"][0]["max"]), (1, 4))
        self.assertFalse(report["ok"])

    def test_integers_do_not_drift_from_float(self) -> None:
        self.assertEqual(anomalies("n\n1\n2\n2.5\n", "type_drift_rows"), [])


class TestDialect(unittest.TestCase):
    def test_detects_delimiters(self) -> None:
        for delimiter in (",", ";", "\t", "|"):
            with self.subTest(delimiter=delimiter):
                text = f"a{delimiter}b\n1{delimiter}2\n"
                report = profile_csv(text)
                self.assertEqual(report["dialect"]["delimiter"], delimiter)
                self.assertEqual(report["column_count"], 2)

    def test_quoted_delimiters_and_other_candidates_in_cells(self) -> None:
        report = profile_csv('a;b\n"x;y";1,5\nz;2,5\n')
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["columns"][0]["min"], "x;y")
        self.assertTrue(report["ok"])

    def test_newlines_inside_cells_are_not_line_terminators(self) -> None:
        text = 'n,s\r\n1,"a\nb\nc\nd"\r\n2,x\r\noops,y\r\n'
        report = profile_csv(text)
        self.assertEqual(report["dialect"]["line_terminator"], "\r\n")
        self.assertEqual(
            [d["line"] for d in report["anomalies"]["type_drift_rows"]], [7]
        )

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a:b\n1:2\n", delimiter=":")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_byte_order_mark_is_dropped(self) -> None:
        self.assertEqual(column('\ufeff"a",b\n1,2\n')["name"], "a")


class TestReport(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text, blank_lines in (("", []), ("\ufeff", []), ("\n  \n", [1, 2])):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertIsNone(report["header_line"])
                self.assertEqual(report["columns"], [])
                self.assertEqual((report["row_count"], report["column_count"]), (0, 0))
                self.assertEqual(report["blank_lines"], blank_lines)
                self.assertTrue(report["ok"])
                json.dumps(report, allow_nan=False)

    def test_header_only(self) -> None:
        report = profile_csv("a,b")
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["row_count"], 0)
        self.assertIsNone(report["dialect"]["line_terminator"])
        self.assertTrue(report["ok"])

    def test_report_is_deterministic_json_in_column_order(self) -> None:
        text = "z,a,z\n1,nan,2024-01-01\nx,inf\n2,1.5,true,9\n"
        report = profile_csv(text)
        encoded = json.dumps(report, allow_nan=False)
        self.assertEqual(encoded, json.dumps(profile_csv(text), allow_nan=False))
        self.assertEqual(json.loads(encoded), report)
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3])
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "z"])

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b")
        with self.assertRaises(TypeError):
            profile_csv("a", delimiter=1)
        with self.assertRaises(TypeError):
            profile_csv("a", high_null_threshold=True)
        for kwargs in (
            {"delimiter": ""},
            {"delimiter": "::"},
            {"delimiter": "\n"},
            {"high_null_threshold": 0},
            {"high_null_threshold": 1.1},
            {"high_null_threshold": float("nan")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                profile_csv("a", **kwargs)

    def test_unparseable_csv_names_the_line(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            profile_csv("a\n" + "x" * 200_000 + "\n")


if __name__ == "__main__":
    unittest.main()
