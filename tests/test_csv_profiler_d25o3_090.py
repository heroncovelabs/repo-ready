import json
import unittest

from repo_ready.csv_profiler_d25o3_090 import CsvProfileError, profile_csv

NO_ANOMALIES = {
    "ragged_rows": [],
    "duplicate_headers": [],
    "high_null_columns": [],
    "type_drift": [],
}


def column(report: dict, position: int) -> dict:
    return report["columns"][position - 1]


def summary(report: dict) -> list[tuple]:
    return [(c["type"], c["min"], c["max"]) for c in report["columns"]]


class TestTypes(unittest.TestCase):
    def test_each_type_and_bounds(self) -> None:
        report = profile_csv(
            "i,f,b,d,s\n"
            "10,1.5,true,2024-02-29,pear\n"
            "-2,2,FALSE,2023-12-31,apple\n"
        )

        self.assertEqual(
            summary(report),
            [
                ("int", -2, 10),
                ("float", 1.5, 2.0),
                ("bool", False, True),
                ("iso_date", "2023-12-31", "2024-02-29"),
                ("string", "apple", "pear"),
            ],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["i", "f", "b", "d", "s"])
        self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_nulls_and_distinct_counts(self) -> None:
        report = profile_csv("a,b\n1,x\n,x\n1,y\n2,x\n", high_null_threshold=0.25)

        self.assertEqual(column(report, 1)["null_count"], 1)
        self.assertEqual(column(report, 1)["null_rate"], 0.25)
        self.assertEqual(column(report, 1)["distinct_count"], 2)
        self.assertEqual(column(report, 2)["distinct_count"], 2)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"position": 1, "name": "a", "null_rate": 0.25}],
        )

    def test_invalid_dates_and_non_finite_numbers_are_strings(self) -> None:
        report = profile_csv("d,n\n2023-02-29,nan\n2024-13-01,inf\n20240101x,1e999\n")

        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        json.dumps(report, allow_nan=False)

    def test_date_drift(self) -> None:
        report = profile_csv("d\n2024-01-01\n2024-02-30\n2024-03-01\n")

        self.assertEqual(column(report, 1)["type"], "iso_date")
        self.assertEqual(column(report, 1)["max"], "2024-03-01")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 3,
                    "position": 1,
                    "name": "d",
                    "expected_type": "iso_date",
                    "actual_type": "string",
                    "value": "2024-02-30",
                }
            ],
        )

    def test_mixed_types_drift_sorted_by_column_then_line(self) -> None:
        report = profile_csv("a,b\n1,true\n2,7\noops,false\n3,true\n2.5,no\n")

        self.assertEqual(summary(report), [("float", 1.0, 3.0), ("bool", False, True)])
        self.assertEqual(
            [(d["position"], d["line"], d["actual_type"]) for d in report["anomalies"]["type_drift"]],
            [(1, 4, "string"), (2, 3, "int"), (2, 6, "string")],
        )

    def test_no_majority_is_string_without_drift(self) -> None:
        report = profile_csv("a\n1\nx\n")

        self.assertEqual(column(report, 1)["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])


class TestStructure(unittest.TestCase):
    def test_ragged_rows_have_exact_lines_and_are_not_profiled(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n\n4,5,999\n6,7\n")

        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected_fields": 2, "actual_fields": 1},
                {"line": 4, "expected_fields": 2, "actual_fields": 0},
                {"line": 5, "expected_fields": 2, "actual_fields": 3},
            ],
        )
        self.assertEqual(report["row_count"], 5)
        self.assertEqual(report["profiled_row_count"], 2)
        self.assertEqual(column(report, 2)["max"], 7)

    def test_multiline_fields_keep_physical_line_numbers(self) -> None:
        report = profile_csv('a,b\r\n"x\r\ny",1\r\nz\r\n')

        self.assertEqual(report["anomalies"]["ragged_rows"][0]["line"], 4)
        self.assertEqual(report["dialect"]["line_terminator"], "\r\n")

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,id\n1,a,2,b,3\n")

        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 1, "positions": [1, 3, 5]},
                {"name": "name", "line": 1, "positions": [2, 4]},
            ],
        )
        self.assertEqual(column(report, 3)["min"], 2)

    def test_leading_blank_lines_before_header(self) -> None:
        report = profile_csv("\n\na,a\n1\n")

        self.assertEqual(report["anomalies"]["duplicate_headers"][0]["line"], 3)
        self.assertEqual(report["anomalies"]["ragged_rows"][0]["line"], 4)

    def test_empty_inputs(self) -> None:
        for text in ("", "\n", "\r\n\r\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["anomalies"], NO_ANOMALIES)
            self.assertEqual(report["dialect"]["delimiter"], ",")

    def test_header_only(self) -> None:
        report = profile_csv("a,b", high_null_threshold=0)

        self.assertEqual(summary(report), [("string", None, None)] * 2)
        self.assertEqual(column(report, 1)["null_rate"], 0.0)
        self.assertEqual(report["anomalies"], NO_ANOMALIES)
        self.assertIsNone(report["dialect"]["line_terminator"])


class TestDialectAndErrors(unittest.TestCase):
    def test_delimiter_detection(self) -> None:
        for delimiter in (",", ";", "\t", "|"):
            report = profile_csv(f"a{delimiter}b\n1{delimiter}2\n")
            self.assertEqual(report["dialect"]["delimiter"], delimiter)
            self.assertEqual(len(report["columns"]), 2)

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a,b\n1,2\n", delimiter=";")

        self.assertEqual([c["name"] for c in report["columns"]], ["a,b"])

    def test_deterministic_and_serializable(self) -> None:
        text = "a;b\n1;\n2;x\n"

        first = profile_csv(text)

        self.assertEqual(json.dumps(first), json.dumps(profile_csv(text)))
        self.assertEqual(json.loads(json.dumps(first)), first)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a\n")
        with self.assertRaises(TypeError):
            profile_csv("a", delimiter=1)
        for delimiter in ("", ",,", '"', "\n"):
            with self.assertRaises(ValueError):
                profile_csv("a", delimiter=delimiter)
        for threshold in (True, "0.5", None):
            with self.assertRaises(TypeError):
                profile_csv("a", high_null_threshold=threshold)
        for threshold in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                profile_csv("a", high_null_threshold=threshold)

    def test_oversized_field_raises_profile_error(self) -> None:
        with self.assertRaises(CsvProfileError):
            profile_csv("a\n" + "x" * 200_000 + "\n", delimiter=",")


if __name__ == "__main__":
    unittest.main()
