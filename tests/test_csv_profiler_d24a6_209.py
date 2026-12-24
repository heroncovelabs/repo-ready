import json
import unittest

from repo_ready.csv_profiler_d24a6_209 import profile_csv

NO_ANOMALIES = {
    "ragged_rows": [],
    "duplicate_headers": [],
    "high_null_columns": [],
    "type_drift": [],
}


def summary(column: dict) -> tuple:
    return (column["type"], column["min"], column["max"], column["distinct_count"])


class TestSchema(unittest.TestCase):
    def test_types_and_bounds(self) -> None:
        report = profile_csv(
            "i,f,b,d,s\n"
            "3,1,TRUE,2024-02-29,pear\n"
            "-1,2.5,false,2023-12-31,apple\n"
            "3,1e1,true,2024-01-01,pear\n"
        )

        self.assertEqual(
            [summary(column) for column in report["columns"]],
            [
                ("int", -1, 3, 2),
                ("float", 1.0, 10.0, 3),
                ("bool", False, True, 3),
                ("iso_date", "2023-12-31", "2024-02-29", 3),
                ("string", "apple", "pear", 2),
            ],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["i", "f", "b", "d", "s"])
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4, 5])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_invalid_dates_and_non_finite_numbers_are_strings(self) -> None:
        report = profile_csv("d,n\n2023-02-29,nan\n2024-13-01,1e999\n")

        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])

    def test_tied_mixed_types_are_string(self) -> None:
        report = profile_csv("a\n1\nx\n")

        self.assertEqual(summary(report["columns"][0]), ("string", "1", "x", 2))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_null_rates(self) -> None:
        report = profile_csv("a,b,c\n1,,\n2,  ,\n3,x,\n4,y,\n")
        columns = report["columns"]

        self.assertEqual([c["null_count"] for c in columns], [0, 2, 4])
        self.assertEqual([c["null_rate"] for c in columns], [0.0, 0.5, 1.0])
        self.assertEqual(summary(columns[2]), ("string", None, None, 0))
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [
                {"column": 2, "name": "b", "null_rate": 0.5},
                {"column": 3, "name": "c", "null_rate": 1.0},
            ],
        )

    def test_custom_threshold(self) -> None:
        report = profile_csv("a,b\n1,\n2,3\n", high_null_threshold=0.75)

        self.assertEqual(report["anomalies"]["high_null_columns"], [])


class TestAnomalies(unittest.TestCase):
    def test_type_drift_sorted_by_column_then_line(self) -> None:
        report = profile_csv("n,d\n1,oops\n2,2024-01-01\nabc,2024-01-02\n4,2024-01-03\n")

        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "column": 1,
                    "name": "n",
                    "line": 4,
                    "value": "abc",
                    "expected_type": "int",
                    "actual_type": "string",
                },
                {
                    "column": 2,
                    "name": "d",
                    "line": 2,
                    "value": "oops",
                    "expected_type": "iso_date",
                    "actual_type": "string",
                },
            ],
        )
        self.assertEqual(summary(report["columns"][0]), ("int", 1, 4, 4))

    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n1,2\n\n1,2,3,4\n")

        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_line_numbers_with_multiline_fields_and_crlf(self) -> None:
        report = profile_csv('a,b\r\n"x\r\ny",1\r\nz\r\nw,q\r\nv,2\r\nu,3\r\n')

        self.assertEqual(
            report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}]
        )
        self.assertEqual([d["line"] for d in report["anomalies"]["type_drift"]], [5])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,id\n1,a,2,b,3\n")

        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "positions": [1, 3, 5], "line": 2},
                {"name": "name", "positions": [2, 4], "line": 2},
            ],
        )
        self.assertEqual(report["column_count"], 5)

    def test_single_column_blank_line_is_null(self) -> None:
        report = profile_csv("a\n1\n\n2\n")

        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["columns"][0]["null_count"], 1)


class TestDialectAndInput(unittest.TestCase):
    def test_delimiter_detection(self) -> None:
        for delimiter in (",", ";", "\t", "|"):
            report = profile_csv(f"a{delimiter}b\n1{delimiter}2\n")
            self.assertEqual(report["dialect"], {"delimiter": delimiter, "quotechar": '"'})
            self.assertEqual(report["column_count"], 2)

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n", delimiter=",")

        self.assertEqual(report["column_count"], 1)

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            self.assertEqual(
                profile_csv(text),
                {
                    "dialect": {"delimiter": ",", "quotechar": '"'},
                    "row_count": 0,
                    "column_count": 0,
                    "columns": [],
                    "anomalies": NO_ANOMALIES,
                },
            )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n", high_null_threshold=0)

        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertEqual(summary(report["columns"][0]), ("string", None, None, 0))
        self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_report_is_deterministic_json(self) -> None:
        text = "a,b\n1,2024-01-01\n,x\n"
        report = profile_csv(text)

        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual(profile_csv(text), report)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a")
        with self.assertRaises(TypeError):
            profile_csv("a", delimiter=1)
        for delimiter in ("", ",,", '"', "\n"):
            with self.assertRaises(ValueError):
                profile_csv("a", delimiter=delimiter)
        for value in (True, "0.5", None):
            with self.assertRaises(TypeError):
                profile_csv("a", high_null_threshold=value)
        for value in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                profile_csv("a", high_null_threshold=value)

    def test_oversized_field_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n" + "x" * 200_000 + "\n")


if __name__ == "__main__":
    unittest.main()
