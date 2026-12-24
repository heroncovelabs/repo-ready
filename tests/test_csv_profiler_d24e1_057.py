import json
import unittest

from repo_ready.csv_profiler_d24e1_057 import profile_csv

NO_ANOMALIES = {
    "ragged_rows": [],
    "duplicate_headers": [],
    "high_null_columns": [],
    "type_drift": [],
}


def column(text: str, **kwargs: object) -> dict:
    return profile_csv(text, **kwargs)["columns"][0]


def summary(text: str) -> tuple:
    result = column(text)
    return result["type"], result["min"], result["max"]


class TestTypes(unittest.TestCase):
    def test_each_type_and_bounds(self) -> None:
        report = profile_csv(
            "i,f,b,d,s\n"
            "10,1.5,true,2024-02-29,pear\n"
            "-2,3,FALSE,2023-12-31,apple\n"
        )

        self.assertEqual(
            [(c["name"], c["type"], c["min"], c["max"]) for c in report["columns"]],
            [
                ("i", "int", -2, 10),
                ("f", "float", 1.5, 3.0),
                ("b", "bool", False, True),
                ("d", "iso_date", "2023-12-31", "2024-02-29"),
                ("s", "string", "apple", "pear"),
            ],
        )
        self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_invalid_iso_dates_are_strings(self) -> None:
        for value in ("2023-02-29", "2024-13-01", "2024/01/01", "2024-1-1"):
            with self.subTest(value=value):
                self.assertEqual(column(f"d\n{value}\n")["type"], "string")

    def test_non_finite_and_padded_numbers_are_strings(self) -> None:
        for value in ("nan", "inf", "1e999", " 1", "1_000", "9" * 5000):
            with self.subTest(value=value[:10]):
                self.assertEqual(column(f"n\n{value}\n")["type"], "string")

    def test_exponent_is_float(self) -> None:
        self.assertEqual(summary("n\n1e3\n.5\n"), ("float", 0.5, 1000.0))

    def test_nulls_and_distinct_counts(self) -> None:
        result = column("a,b\n1,x\n,x\n1,x\n2,x\n")

        self.assertEqual(result["null_count"], 1)
        self.assertEqual(result["null_rate"], 0.25)
        self.assertEqual(result["distinct_count"], 2)

    def test_all_null_column(self) -> None:
        report = profile_csv("a,b\n,1\n,2\n")
        first = report["columns"][0]

        self.assertEqual((first["type"], first["min"], first["max"]), ("string", None, None))
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": 1, "name": "a", "null_rate": 1.0}],
        )


class TestDrift(unittest.TestCase):
    def test_mixed_types_report_drift_by_column_then_line(self) -> None:
        report = profile_csv("n,d\n1,x\nabc,2024-01-01\n3,2024-01-02\n4,2024-01-03\ntrue,7\n")

        self.assertEqual([c["type"] for c in report["columns"]], ["int", "iso_date"])
        self.assertEqual(
            [
                (e["column"], e["line"], e["expected"], e["actual"], e["value"])
                for e in report["anomalies"]["type_drift"]
            ],
            [
                (1, 3, "int", "string", "abc"),
                (1, 6, "int", "bool", "true"),
                (2, 2, "iso_date", "string", "x"),
                (2, 6, "iso_date", "int", "7"),
            ],
        )
        self.assertEqual(report["columns"][0]["max"], 4)
        self.assertEqual(report["columns"][0]["distinct_count"], 5)

    def test_no_majority_is_string_without_drift(self) -> None:
        report = profile_csv("a\n1\nx\n")

        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_line_numbers_follow_multiline_fields(self) -> None:
        report = profile_csv('n,t\n1,"two\nlines"\n2,b\nx,c\n')

        self.assertEqual([e["line"] for e in report["anomalies"]["type_drift"]], [5])


class TestStructure(unittest.TestCase):
    def test_ragged_rows_are_reported_and_excluded(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n\n4,5,oops\n6,7\n")

        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 2, "actual": 1},
                {"line": 4, "expected": 2, "actual": 0},
                {"line": 5, "expected": 2, "actual": 3},
            ],
        )
        self.assertEqual(report["row_count"], 5)
        self.assertEqual(report["profiled_row_count"], 2)
        self.assertEqual(report["columns"][0]["max"], 6)

    def test_blank_line_is_null_in_single_column(self) -> None:
        report = profile_csv("a\n1\n\n2\n")

        self.assertEqual(report["columns"][0]["null_count"], 1)
        self.assertEqual(report["anomalies"]["ragged_rows"], [])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,id\n")

        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 2, "columns": [1, 3, 5]},
                {"name": "name", "line": 2, "columns": [2, 4]},
            ],
        )
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_threshold(self) -> None:
        text = "a,b\n,1\n2,3\n"

        self.assertEqual(len(profile_csv(text)["anomalies"]["high_null_columns"]), 1)
        self.assertEqual(
            profile_csv(text, high_null_threshold=0.75)["anomalies"]["high_null_columns"], []
        )


class TestEmptyInput(unittest.TestCase):
    def test_empty_and_blank_text(self) -> None:
        for text in ("", "\n\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertIsNone(report["header_line"])
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n", high_null_threshold=0)

        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"], NO_ANOMALIES)


class TestDialect(unittest.TestCase):
    def test_delimiters_are_inferred(self) -> None:
        for delimiter in (",", ";", "\t", "|"):
            with self.subTest(delimiter=delimiter):
                report = profile_csv(f"a{delimiter}b\r\n1{delimiter}2\r\n")
                self.assertEqual(
                    report["dialect"],
                    {"delimiter": delimiter, "quotechar": '"', "lineterminator": "\r\n"},
                )
                self.assertEqual(len(report["columns"]), 2)

    def test_explicit_delimiter_and_quotechar(self) -> None:
        report = profile_csv("a:b\n'x:y':2\n", delimiter=":", quotechar="'")

        self.assertEqual(report["columns"][0]["min"], "x:y")


class TestReportAndErrors(unittest.TestCase):
    def test_report_is_deterministic_json(self) -> None:
        text = "z,a\n1,2024-01-01\nx\n"

        first = json.dumps(profile_csv(text))

        self.assertEqual(first, json.dumps(profile_csv(text)))
        self.assertEqual([c["name"] for c in json.loads(first)["columns"]], ["z", "a"])

    def test_type_errors(self) -> None:
        for args, kwargs in (
            ((b"a",), {}),
            (("a",), {"delimiter": 1}),
            (("a",), {"quotechar": None}),
            (("a",), {"high_null_threshold": True}),
            (("a",), {"high_null_threshold": "0.5"}),
        ):
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(TypeError):
                profile_csv(*args, **kwargs)

    def test_value_errors(self) -> None:
        for kwargs in (
            {"delimiter": ""},
            {"delimiter": ",,"},
            {"delimiter": "\n"},
            {"delimiter": '"'},
            {"high_null_threshold": 1.5},
            {"high_null_threshold": float("nan")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                profile_csv("a", **kwargs)

    def test_unparseable_csv_raises_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid CSV at line 2"):
            profile_csv("a\n" + "x" * 200_000, delimiter=",")


if __name__ == "__main__":
    unittest.main()
