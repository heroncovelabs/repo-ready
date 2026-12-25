import json
import unittest

from repo_ready.csv_profiler_d25o1_007 import CSVProfileError, profile_csv

NO_ANOMALIES = {
    "ragged_rows": [],
    "duplicate_headers": [],
    "high_null_columns": [],
    "type_drift": [],
}


def column(report: dict, index: int) -> dict:
    return report["columns"][index - 1]


class TestTypes(unittest.TestCase):
    def test_each_type_and_bounds(self) -> None:
        report = profile_csv(
            "i,f,b,d,s\n"
            "10,1.5,true,2024-02-29,pear\n"
            "-2,2,FALSE,2023-12-31,apple\n"
            "10,1e2,True,2024-01-01,pear\n"
        )

        summary = [
            (c["name"], c["type"], c["distinct_count"], c["min"], c["max"])
            for c in report["columns"]
        ]
        self.assertEqual(
            summary,
            [
                ("i", "int", 2, -2, 10),
                ("f", "float", 3, 1.5, 100.0),
                ("b", "bool", 3, False, True),
                ("d", "iso_date", 3, "2023-12-31", "2024-02-29"),
                ("s", "string", 2, "apple", "pear"),
            ],
        )
        self.assertEqual(report["anomalies"], NO_ANOMALIES)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)

    def test_invalid_dates_and_non_finite_numbers_are_strings(self) -> None:
        report = profile_csv("a,b,c,d\n2023-02-29,nan,1e999, 1\n")

        self.assertEqual([c["type"] for c in report["columns"]], ["string"] * 4)

    def test_null_rate_and_all_null_column(self) -> None:
        report = profile_csv("a,b\n1,\n,\n3,\n", high_null_threshold=0.5)

        self.assertEqual((column(report, 1)["null_count"], column(report, 1)["null_rate"]), (1, 0.333333))
        self.assertEqual(
            column(report, 2),
            {
                "index": 2,
                "name": "b",
                "type": "string",
                "null_count": 3,
                "null_rate": 1.0,
                "distinct_count": 0,
                "min": None,
                "max": None,
            },
        )
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"index": 2, "name": "b", "null_rate": 1.0}],
        )

    def test_high_null_threshold_is_inclusive(self) -> None:
        report = profile_csv("a,b\n1,\n2,x\n")

        self.assertEqual([c["index"] for c in report["anomalies"]["high_null_columns"]], [2])


class TestTypeDrift(unittest.TestCase):
    def test_drift_lines_sorted_by_column_then_line(self) -> None:
        report = profile_csv(
            "n,d\n1,oops\n2,2024-01-02\nx,2024-01-03\n3,7\n2.5,2024-01-04\n"
        )

        drift = [
            (e["column_index"], e["line"], e["value"], e["expected_type"], e["actual_type"])
            for e in report["anomalies"]["type_drift"]
        ]
        self.assertEqual(
            drift,
            [
                (1, 4, "x", "float", "string"),
                (2, 2, "oops", "iso_date", "string"),
                (2, 5, "7", "iso_date", "int"),
            ],
        )
        self.assertEqual(column(report, 1)["type"], "string")

    def test_no_majority_means_no_drift(self) -> None:
        report = profile_csv("a\n1\nx\n")

        self.assertEqual(column(report, 1)["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_line_numbers_follow_multiline_fields(self) -> None:
        report = profile_csv('a,b\r\n1,"x\r\ny"\r\n2,z\r\nbad,z\r\n3,z\r\n')

        self.assertEqual([e["line"] for e in report["anomalies"]["type_drift"]], [5])


class TestStructure(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n1,2\n\n1,2,3,4\n4,5,6\n")

        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected_fields": 3, "actual_fields": 2},
                {"line": 4, "expected_fields": 3, "actual_fields": 0},
                {"line": 5, "expected_fields": 3, "actual_fields": 4},
            ],
        )
        self.assertEqual(report["row_count"], 5)
        self.assertEqual(column(report, 1)["max"], 4)

    def test_blank_line_in_single_column_file_is_null(self) -> None:
        report = profile_csv("a\n1\n\n2\n")

        self.assertEqual(column(report, 1)["null_count"], 1)
        self.assertEqual(report["anomalies"]["ragged_rows"], [])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,id\n")

        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "column_indexes": [1, 3, 5], "line": 2},
                {"name": "name", "column_indexes": [2, 4], "line": 2},
            ],
        )

    def test_empty_inputs(self) -> None:
        for text in ("", "\n", "\r\n\r\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertIsNone(report["header_line"])
                self.assertEqual((report["column_count"], report["row_count"]), (0, 0))
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n", high_null_threshold=0)

        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"], NO_ANOMALIES)


class TestDialectAndErrors(unittest.TestCase):
    def test_delimiter_detection(self) -> None:
        for delimiter in (",", ";", "\t", "|"):
            with self.subTest(delimiter=delimiter):
                report = profile_csv(f"a{delimiter}b\n1{delimiter}2\n")
                self.assertEqual(report["dialect"]["delimiter"], delimiter)
                self.assertEqual(report["column_count"], 2)

    def test_explicit_delimiter_overrides_detection(self) -> None:
        report = profile_csv("a;b\n1;2\n", delimiter=",")

        self.assertEqual(report["column_count"], 1)

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "a,a\n1,x\ny\n"
        first = profile_csv(text)

        self.assertEqual(json.dumps(first, allow_nan=False), json.dumps(profile_csv(text), allow_nan=False))

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b")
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
        with self.assertRaises(CSVProfileError):
            profile_csv("a\n" + "x" * 200_000 + "\n")


if __name__ == "__main__":
    unittest.main()
