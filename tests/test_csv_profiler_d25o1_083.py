import json
import unittest

from repo_ready.csv_profiler_d25o1_083 import profile_csv

NO_ANOMALIES = {
    "ragged_rows": [],
    "duplicate_headers": [],
    "high_null_columns": [],
    "type_drift": [],
}


def column(report: dict, number: int) -> dict:
    return report["columns"][number - 1]


class TestSchema(unittest.TestCase):
    def test_types_bounds_and_distinct_counts(self) -> None:
        report = profile_csv(
            "i,f,b,d,s\n"
            "2,1.5,true,2024-02-29,pear\n"
            "-10,2,FALSE,2023-12-31,apple\n"
            "2,1e1,True,2024-01-01,pear\n"
        )

        summary = [
            (c["name"], c["type"], c["min"], c["max"], c["distinct_count"])
            for c in report["columns"]
        ]
        self.assertEqual(
            summary,
            [
                ("i", "int", -10, 2, 2),
                ("f", "float", 1.5, 10.0, 3),
                ("b", "bool", False, True, 3),
                ("d", "iso_date", "2023-12-31", "2024-02-29", 3),
                ("s", "string", "apple", "pear", 2),
            ],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])
        self.assertEqual(report["anomalies"], NO_ANOMALIES)
        self.assertIs(report["ok"], True)

    def test_invalid_dates_and_non_finite_numbers_are_strings(self) -> None:
        for value in ("2023-02-29", "2024-13-01", "2024/01/01", "nan", "inf", "1e999", " 1", "1_000"):
            with self.subTest(value=value):
                report = profile_csv(f"a\n{value}\n")
                self.assertEqual(column(report, 1)["type"], "string")

    def test_huge_digit_strings_are_strings(self) -> None:
        for value in ("1" * 400, "0" * 5000):
            report = profile_csv(f"a\n{value}\n")
            self.assertEqual(column(report, 1)["type"], "string")

    def test_null_rates(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n", high_null_threshold=1)

        self.assertEqual(column(report, 1)["null_rate"], 0.0)
        self.assertEqual(column(report, 2)["null_count"], 2)
        self.assertEqual(column(report, 2)["null_rate"], 0.666667)

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "z,a\n1,x\nq,\n"
        first = profile_csv(text)

        self.assertEqual(json.loads(json.dumps(first, allow_nan=False)), first)
        self.assertEqual(json.dumps(first), json.dumps(profile_csv(text)))
        self.assertEqual([c["name"] for c in first["columns"]], ["z", "a"])


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n\n4,5,6\n")

        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected_fields": 2, "actual_fields": 1},
                {"line": 4, "expected_fields": 2, "actual_fields": 0},
                {"line": 5, "expected_fields": 2, "actual_fields": 3},
            ],
        )
        self.assertEqual(column(report, 2)["null_count"], 2)
        self.assertIs(report["ok"], False)

    def test_line_numbers_with_multiline_fields(self) -> None:
        report = profile_csv('a,b\r\n"x\r\ny",1\r\nz\r\n')

        self.assertEqual([r["line"] for r in report["anomalies"]["ragged_rows"]], [4])
        self.assertEqual(report["dialect"]["line_terminator"], "\r\n")

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,id\n1,a,2,b,3\n")

        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 2, "columns": [1, 3, 5]},
                {"name": "name", "line": 2, "columns": [2, 4]},
            ],
        )
        self.assertEqual(report["column_count"], 5)
        self.assertIs(report["ok"], False)

    def test_high_null_columns_at_threshold(self) -> None:
        report = profile_csv("a,b\n1,\n2,3\n")

        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": 2, "name": "b", "null_rate": 0.5, "lines": [2]}],
        )

    def test_blank_line_is_null_in_single_column_file(self) -> None:
        report = profile_csv("a\n1\n\n2\n")

        self.assertEqual(report["anomalies"]["ragged_rows"], [])
        self.assertEqual(column(report, 1)["null_count"], 1)

    def test_type_drift_with_mixed_types(self) -> None:
        report = profile_csv("n,d\n1,2024-01-01\n2,soon\n2.5,2024-01-02\noops,7\n3,2024-01-03\n")

        self.assertEqual(column(report, 1)["type"], "string")
        self.assertEqual((column(report, 1)["min"], column(report, 1)["max"]), ("1", "oops"))
        self.assertEqual(
            [
                (d["column"], d["line"], d["expected_type"], d["actual_type"], d["value"])
                for d in report["anomalies"]["type_drift"]
            ],
            [
                (1, 5, "float", "string", "oops"),
                (2, 3, "iso_date", "string", "soon"),
                (2, 5, "iso_date", "int", "7"),
            ],
        )

    def test_type_drift_tie_goes_to_first_seen(self) -> None:
        drift = profile_csv("a\n1\nx\n")["anomalies"]["type_drift"]

        self.assertEqual([d["line"] for d in drift], [3])
        self.assertEqual(profile_csv("a\nx\n1\n")["anomalies"]["type_drift"], [])


class TestDialectAndInput(unittest.TestCase):
    def test_detects_delimiters(self) -> None:
        for delimiter in (",", ";", "\t", "|"):
            with self.subTest(delimiter=delimiter):
                report = profile_csv(f"a{delimiter}b\n1{delimiter}2\n")
                self.assertEqual(report["dialect"]["delimiter"], delimiter)
                self.assertEqual(report["column_count"], 2)

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n", delimiter=",")

        self.assertEqual(report["column_count"], 1)

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], NO_ANOMALIES)
                self.assertIs(report["ok"], True)
        self.assertIsNone(profile_csv("")["dialect"]["line_terminator"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")

        self.assertEqual(
            column(report, 1),
            {
                "index": 1,
                "name": "a",
                "type": "string",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 0,
                "min": None,
                "max": None,
            },
        )
        self.assertIs(report["ok"], True)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a\n")
        with self.assertRaises(TypeError):
            profile_csv("a\n", delimiter=1)
        for delimiter in ("", ",,", '"', "\n"):
            with self.assertRaises(ValueError):
                profile_csv("a\n", delimiter=delimiter)
        for threshold in (True, "0.5"):
            with self.assertRaises(TypeError):
                profile_csv("a\n", high_null_threshold=threshold)
        for threshold in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                profile_csv("a\n", high_null_threshold=threshold)

    def test_malformed_quoting_raises_value_error(self) -> None:
        cases = (
            ('a,b\n1,"x\n2\n3,4,5\n', 2),
            ('a;b\n1;"x\n2\n3;4;5\n', 2),
            ('a,"b\n1,2\n', 1),
            ('a,b\n1,2\n"x"y,3\n', 3),
        )
        for text, line in cases:
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, f"malformed CSV at line {line}:"):
                    profile_csv(text)

    def test_oversized_field_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n" + "x" * 200_000 + "\n")


if __name__ == "__main__":
    unittest.main()
