import json
import unittest
from typing import Any

from repo_ready.csv_profiler_d24a6_257 import profile_csv


def column(text: str, index: int = 0) -> dict[str, Any]:
    return profile_csv(text)["columns"][index]


def bounds(profile: dict[str, Any]) -> tuple[Any, Any, Any]:
    return profile["type"], profile["min"], profile["max"]


class TestColumnProfiles(unittest.TestCase):
    def test_infers_every_type_with_bounds(self) -> None:
        report = profile_csv(
            "id,price,active,day,name\n"
            "10,1.5,true,2024-02-29,bob\n"
            "9,-2e1,FALSE,2023-12-31,alice\n"
            "-3,7,True,2024-01-01,carol\n"
        )
        self.assertEqual(
            [bounds(profile) for profile in report["columns"]],
            [
                ("int", -3, 10),
                ("float", -20.0, 7.0),
                ("bool", False, True),
                ("iso_date", "2023-12-31", "2024-02-29"),
                ("string", "alice", "carol"),
            ],
        )
        self.assertEqual([p["distinct_count"] for p in report["columns"]], [3, 3, 2, 3, 3])
        self.assertEqual(report["type_drift_rows"], [])

    def test_int_column_widens_to_float_without_drift(self) -> None:
        report = profile_csv("n\n1\n2\n2.0\n")
        profile = report["columns"][0]
        self.assertEqual(bounds(profile), ("float", 1.0, 2.0))
        self.assertIsInstance(profile["min"], float)
        self.assertEqual(profile["distinct_count"], 2)
        self.assertEqual(report["type_drift_rows"], [])

    def test_null_rate_and_distinct_count(self) -> None:
        profile = column("a,b\n1,x\n,x\nNULL,x\n1,x\nn/a,x\n2,x\n")
        self.assertEqual(profile["null_count"], 3)
        self.assertEqual(profile["null_rate"], 0.5)
        self.assertEqual(profile["distinct_count"], 2)
        self.assertEqual(profile["type"], "int")

    def test_all_null_column(self) -> None:
        profile = column("a,b\n,1\n,2\n")
        self.assertEqual(bounds(profile), ("string", None, None))
        self.assertEqual((profile["null_rate"], profile["distinct_count"]), (1.0, 0))

    def test_bool_and_int_are_distinct_values(self) -> None:
        self.assertEqual(column("a\n1\n1\ntrue\n")["distinct_count"], 2)

    def test_iso_dates_must_be_real_calendar_dates(self) -> None:
        report = profile_csv("day\n2024-01-31\n2024-02-30\n2024-03-01\n20240401\n2024-05-01\n")
        self.assertEqual(
            bounds(report["columns"][0]), ("iso_date", "2024-01-31", "2024-05-01")
        )
        self.assertEqual(
            [(d["line"], d["actual"], d["value"]) for d in report["type_drift_rows"]],
            [(3, "string", "2024-02-30"), (5, "int", "20240401")],
        )

    def test_overflowing_numbers_stay_json_safe(self) -> None:
        text = "a\n1e999\n" + "9" * 5000 + "\n"
        self.assertEqual(column(text)["type"], "string")
        json.dumps(profile_csv(text), allow_nan=False)


class TestAnomalies(unittest.TestCase):
    def test_mixed_types_report_the_minority_as_drift(self) -> None:
        report = profile_csv("a,b\n1,x\noops,y\n3,z\n4,2024-01-01\n")
        self.assertEqual(bounds(report["columns"][0]), ("int", 1, 4))
        self.assertEqual(
            report["columns"][0]["type_counts"],
            {"int": 3, "float": 0, "bool": 0, "iso_date": 0, "string": 1},
        )
        self.assertEqual(
            report["type_drift_rows"],
            [
                {
                    "line": 3,
                    "index": 0,
                    "name": "a",
                    "expected": "int",
                    "actual": "string",
                    "value": "oops",
                },
                {
                    "line": 5,
                    "index": 1,
                    "name": "b",
                    "expected": "string",
                    "actual": "iso_date",
                    "value": "2024-01-01",
                },
            ],
        )

    def test_no_majority_falls_back_to_string(self) -> None:
        report = profile_csv("a\n1\nx\n")
        self.assertEqual(bounds(report["columns"][0]), ("string", "1", "x"))
        self.assertEqual([d["line"] for d in report["type_drift_rows"]], [2])

    def test_drift_is_sorted_by_line_then_column(self) -> None:
        report = profile_csv("a,b\n1,1\n1,x\nx,x\n1,1\n1,1\n")
        self.assertEqual(
            [(d["line"], d["index"]) for d in report["type_drift_rows"]], [(3, 1), (4, 0), (4, 1)]
        )

    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n1,2\n1,2,3,4\n")
        self.assertEqual(
            report["ragged_rows"],
            [
                {"line": 3, "kind": "short", "expected_fields": 3, "actual_fields": 2},
                {"line": 4, "kind": "long", "expected_fields": 3, "actual_fields": 4},
            ],
        )
        self.assertEqual(report["columns"][2]["null_count"], 1)
        self.assertEqual(report["column_count"], 3)

    def test_line_numbers_across_multiline_fields_and_blank_lines(self) -> None:
        for newline in ("\n", "\r\n", "\r"):
            with self.subTest(newline=newline):
                text = newline.join(["", "n,t", '1,"x', "", 'y"', "", "2", "bad,z", "3,w", "4,v"])
                report = profile_csv(text)
                self.assertEqual(report["header_line"], 2)
                self.assertEqual(report["blank_lines"], [1, 6])
                self.assertEqual([r["line"] for r in report["ragged_rows"]], [7])
                self.assertEqual([d["line"] for d in report["type_drift_rows"]], [8])
                self.assertEqual(report["dialect"]["lineterminator"], newline)

    def test_quoted_empty_cells_are_rows_not_blank_lines(self) -> None:
        report = profile_csv('a\n1\n""\n"  "\n  \n')
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["columns"][0]["null_count"], 2)
        self.assertEqual(report["high_null_columns"][0]["null_lines"], [3, 4])
        self.assertEqual(report["blank_lines"], [5])

        report = profile_csv('a, b\n1, 2\n""\n  \n')
        self.assertEqual([r["line"] for r in report["ragged_rows"]], [3])
        self.assertEqual(report["blank_lines"], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name, id,Name,name,id\n1,a,2,b,c,3\n")
        self.assertEqual(
            report["duplicate_headers"],
            [
                {"line": 2, "name": "id", "indexes": [0, 2, 5]},
                {"line": 2, "name": "name", "indexes": [1, 4]},
            ],
        )
        self.assertEqual([p["max"] for p in report["columns"]], [1, "a", 2, "b", "c", 3])

    def test_high_null_columns(self) -> None:
        text = "a,b,c\n1,,\n2,,x\n3,5,y\n4,6,z\n"
        report = profile_csv(text)
        self.assertEqual(
            report["high_null_columns"],
            [{"line": 1, "index": 1, "name": "b", "null_rate": 0.5, "null_lines": [2, 3]}],
        )
        strict = profile_csv(text, null_threshold=0.25)
        self.assertEqual([c["name"] for c in strict["high_null_columns"]], ["b", "c"])
        self.assertEqual(profile_csv(text, null_threshold=0.6)["high_null_columns"], [])


class TestDialect(unittest.TestCase):
    def test_detects_each_delimiter(self) -> None:
        for delimiter in (",", "\t", ";", "|"):
            with self.subTest(delimiter=delimiter):
                report = profile_csv(f"a{delimiter}b\n1{delimiter}2\n")
                self.assertEqual(report["dialect"]["delimiter"], delimiter)
                self.assertEqual(report["column_count"], 2)

    def test_decimal_commas_do_not_hide_semicolons(self) -> None:
        self.assertEqual(profile_csv("a;b\n1,5;2,5\n")["dialect"]["delimiter"], ";")

    def test_quoted_fields_after_spaces(self) -> None:
        report = profile_csv('a, b\n1, "x, y"\n')
        self.assertTrue(report["dialect"]["skipinitialspace"])
        self.assertEqual(report["ragged_rows"], [])
        self.assertEqual(report["columns"][1]["min"], "x, y")

    def test_explicit_delimiter(self) -> None:
        self.assertEqual(profile_csv("a:b\n1:2\n", delimiter=":")["column_count"], 2)

    def test_byte_order_mark_is_ignored(self) -> None:
        self.assertEqual(column("\ufeffid\n1\n")["name"], "id")


class TestReport(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text, blank_lines in (("", []), ("\n\n", [1, 2]), ("  \n", [1])):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertIsNone(report["header_line"])
                self.assertEqual((report["row_count"], report["column_count"]), (0, 0))
                self.assertEqual(report["blank_lines"], blank_lines)
                for key in (
                    "columns",
                    "ragged_rows",
                    "duplicate_headers",
                    "high_null_columns",
                    "type_drift_rows",
                ):
                    self.assertEqual(report[key], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b")
        self.assertEqual([p["name"] for p in report["columns"]], ["a", "b"])
        self.assertEqual([p["null_rate"] for p in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["high_null_columns"], [])
        self.assertIsNone(report["dialect"]["lineterminator"])

    def test_deterministic_json_in_column_order(self) -> None:
        text = "z,a,m\n1,true,2024-01-01\nx,,1.5\n2,false,\n"
        report = profile_csv(text)
        self.assertEqual([(p["index"], p["name"]) for p in report["columns"]], [(0, "z"), (1, "a"), (2, "m")])
        encoded = json.dumps(report, allow_nan=False)
        self.assertEqual(encoded, json.dumps(profile_csv(text), allow_nan=False))
        self.assertEqual(json.loads(encoded), report)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n")  # type: ignore[arg-type]
        for threshold in (0, 1.1, float("nan")):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                profile_csv("a\n", null_threshold=threshold)

    def test_csv_errors_carry_the_line(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            profile_csv("a\n" + "x" * 200_000 + "\n")


if __name__ == "__main__":
    unittest.main()
