import json
import unittest

from repo_ready.csv_profiler_d25o3_190 import profile_csv

NO_ANOMALIES = {
    "ragged_rows": [],
    "duplicate_headers": [],
    "high_null_columns": [],
    "type_drift": [],
}


class TestTypes(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        report = profile_csv(
            "i,f,b,d,s\n"
            "10,1.5,true,2024-02-29,pear\n"
            "-2,3,FALSE,2023-12-31,apple\n"
            "10,2e1,True,2024-01-01,pear\n"
        )

        self.assertEqual(
            [
                (c["name"], c["type"], c["min"], c["max"], c["distinct_count"])
                for c in report["columns"]
            ],
            [
                ("i", "int", -2, 10, 2),
                ("f", "float", 1.5, 20.0, 3),
                ("b", "bool", False, True, 3),
                ("d", "iso_date", "2023-12-31", "2024-02-29", 3),
                ("s", "string", "apple", "pear", 2),
            ],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual(report["anomalies"], NO_ANOMALIES)
        self.assertIs(report["ok"], True)

    def test_invalid_dates_and_non_finite_numbers_are_strings(self) -> None:
        for value in ("2023-02-29", "2024-13-01", "2024-1-01","nan", "inf", "1e999", " 1", "1_000"):
            with self.subTest(value=value):
                column = profile_csv(f"a\n{value}\n")["columns"][0]
                self.assertEqual(column["type"], "string")

    def test_mixed_types_report_drift_by_column_then_line(self) -> None:
        report = profile_csv("n,d\n1,2024-01-01\n2,soon\nx,2024-01-03\n3.5,2024-01-04\n")

        self.assertEqual(
            [(c["type"], c["dominant_type"]) for c in report["columns"]],
            [("string", "float"), ("string", "iso_date")],
        )
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": 1,
                    "name": "n",
                    "expected": "float",
                    "actual": "string",
                    "value": "x",
                },
                {
                    "line": 3,
                    "column": 2,
                    "name": "d",
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "soon",
                },
            ],
        )
        self.assertIs(report["ok"], False)

    def test_tie_goes_to_first_seen_type(self) -> None:
        drift = profile_csv("a\ntrue\n7\n")["anomalies"]["type_drift"]

        self.assertEqual([(d["line"], d["expected"], d["actual"]) for d in drift], [(3, "bool", "int")])

    def test_string_dominant_column_has_no_drift(self) -> None:
        report = profile_csv("a\nx\ny\n1\n")

        self.assertEqual(report["anomalies"]["type_drift"], [])


class TestNulls(unittest.TestCase):
    def test_null_rate_and_high_null_columns(self) -> None:
        report = profile_csv("a,b,c\n1,,\n2,,x\n3,5,\n4,,y\n")

        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.75, 0.5])
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [
                {"column": 2, "name": "b", "null_rate": 0.75},
                {"column": 3, "name": "c", "null_rate": 0.5},
            ],
        )

    def test_custom_threshold(self) -> None:
        report = profile_csv("a,b\n1,\n2,3\n", high_null_threshold=0.6)

        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_blank_line_in_single_column_file_is_null(self) -> None:
        report = profile_csv("a\n1\n\n2\n")

        self.assertEqual(report["columns"][0]["null_count"], 1)
        self.assertEqual(report["anomalies"]["ragged_rows"], [])


class TestStructure(unittest.TestCase):
    def test_ragged_rows_have_exact_lines(self) -> None:
        report = profile_csv('a,b\r\n"x\r\ny",1\r\nonly\r\n\r\np,2,extra\r\n')

        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 4, "expected": 2, "actual": 1},
                {"line": 5, "expected": 2, "actual": 0},
                {"line": 6, "expected": 2, "actual": 3},
            ],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(report["columns"][1]["null_count"], 2)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,id\n1,a,2,b,3\n")

        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "columns": [1, 3, 5], "line": 2},
                {"name": "name", "columns": [2, 4], "line": 2},
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], NO_ANOMALIES)
                self.assertIs(report["ok"], True)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n", high_null_threshold=0)

        column = report["columns"][0]
        self.assertEqual(
            (column["type"], column["dominant_type"], column["null_rate"], column["min"]),
            ("string", None, 0.0, None),
        )
        self.assertEqual(report["anomalies"], NO_ANOMALIES)


class TestDialectAndErrors(unittest.TestCase):
    def test_detects_delimiters(self) -> None:
        for delimiter in (",", ";", "\t", "|"):
            with self.subTest(delimiter=delimiter):
                report = profile_csv(f"a{delimiter}b\n1{delimiter}2\n")
                self.assertEqual(report["dialect"], {"delimiter": delimiter, "quotechar": '"'})
                self.assertEqual(report["column_count"], 2)

    def test_detection_skips_candidates_that_fail_to_parse(self) -> None:
        for delimiter in (",", ";"):
            with self.subTest(delimiter=delimiter):
                long_row = delimiter.join(["1"] * 70_000)
                report = profile_csv(f"a{delimiter}b\n{long_row}\n")
                self.assertEqual(report["dialect"]["delimiter"], delimiter)
                self.assertEqual(
                    report["anomalies"]["ragged_rows"],
                    [{"line": 2, "expected": 2, "actual": 70_000}],
                )

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a,b\n1,2\n", delimiter=";")

        self.assertEqual(report["column_count"], 1)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "a;b\n1;x\n;2\n"

        report = profile_csv(text)

        self.assertEqual(report, profile_csv(text))
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_wrong_types(self) -> None:
        for kwargs in ({"delimiter": 1}, {"high_null_threshold": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                profile_csv("a\n", **kwargs)
        with self.assertRaises(TypeError):
            profile_csv(b"a\n")

    def test_out_of_range_values(self) -> None:
        for kwargs in (
            {"delimiter": ""},
            {"delimiter": ",,"},
            {"delimiter": '"'},
            {"delimiter": "\n"},
            {"high_null_threshold": -0.1},
            {"high_null_threshold": 1.1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                profile_csv("a\n", **kwargs)

    def test_oversized_field_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n" + "x" * 200_000 + "\n")


if __name__ == "__main__":
    unittest.main()
