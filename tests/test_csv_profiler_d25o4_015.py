import json
import unittest

from repo_ready.csv_profiler_d25o4_015 import profile_csv

NO_ANOMALIES = {
    "duplicate_headers": [],
    "ragged_rows": [],
    "high_null_columns": [],
    "type_drift": [],
}


def column_types(report: dict) -> list[str]:
    return [column["type"] for column in report["columns"]]


class TestSchema(unittest.TestCase):
    def test_types_bounds_and_column_order(self) -> None:
        text = (
            "z,score,flag,day,name\n"
            "10,1.5,true,2024-02-29,bob\n"
            "-2,3,FALSE,2023-12-31,alice\n"
            "10,-1e2,True,2024-01-01,bob\n"
        )
        report = profile_csv(text)

        self.assertEqual([c["name"] for c in report["columns"]], ["z", "score", "flag", "day", "name"])
        self.assertEqual(column_types(report), ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual(
            [(c["min"], c["max"], c["distinct_count"]) for c in report["columns"]],
            [
                (-2, 10, 2),
                (-100.0, 3.0, 3),
                (False, True, 3),
                ("2023-12-31", "2024-02-29", 3),
                ("alice", "bob", 2),
            ],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual(report["anomalies"], NO_ANOMALIES)
        self.assertIs(report["ok"], True)

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "a,b\n1,\nx,2\n3\n"
        first = profile_csv(text)

        self.assertEqual(first, profile_csv(text))
        self.assertEqual(json.loads(json.dumps(first, allow_nan=False)), first)

    def test_invalid_dates_and_non_finite_numbers_are_strings(self) -> None:
        report = profile_csv("d,n\n2023-02-29,nan\n2023-13-01,1e999\n")

        self.assertEqual(column_types(report), ["string", "string"])

    def test_null_rate_and_distinct_count(self) -> None:
        report = profile_csv("a,b\n1,x\n ,y\n1,z\n", high_null_threshold=1)
        column = report["columns"][0]

        self.assertEqual(column["null_count"], 1)
        self.assertEqual(column["null_rate"], 0.333333)
        self.assertEqual(column["distinct_count"], 1)


class TestAnomalies(unittest.TestCase):
    def test_mixed_types_report_drift_in_column_then_line_order(self) -> None:
        report = profile_csv("a,b\n1,x\n2,true\n3,false\noops,true\n")

        self.assertEqual(column_types(report), ["int", "bool"])
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 5,
                    "column": "a",
                    "position": 1,
                    "expected": "int",
                    "actual": "string",
                    "value": "oops",
                },
                {
                    "line": 2,
                    "column": "b",
                    "position": 2,
                    "expected": "bool",
                    "actual": "string",
                    "value": "x",
                },
            ],
        )
        self.assertEqual((report["columns"][0]["min"], report["columns"][0]["max"]), (1, 3))
        self.assertIs(report["ok"], False)

    def test_no_majority_is_string_without_drift(self) -> None:
        report = profile_csv("a\n1\nx\n")

        self.assertEqual(column_types(report), ["string"])
        self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_ragged_rows_have_physical_line_numbers(self) -> None:
        report = profile_csv('a,b\r\n"multi\r\nline",1\r\nshort\r\n\r\nx,2,extra\r\n')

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
        report = profile_csv("\nid,v,id,v,id\n1,2,3,4,5\n")

        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "positions": [1, 3, 5], "line": 2},
                {"name": "v", "positions": [2, 4], "line": 2},
            ],
        )
        self.assertEqual(len(report["columns"]), 5)

    def test_high_null_threshold_is_inclusive(self) -> None:
        text = "a,b\n1,\n2,3\n"

        self.assertEqual(
            profile_csv(text)["anomalies"]["high_null_columns"],
            [{"name": "b", "position": 2, "null_rate": 0.5, "line": 1}],
        )
        self.assertEqual(
            profile_csv(text, high_null_threshold=0.51)["anomalies"]["high_null_columns"], []
        )

    def test_single_column_blank_line_is_null(self) -> None:
        report = profile_csv("a\n1\n\n2\n")

        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["columns"][0]["null_count"], 1)
        self.assertEqual(report["anomalies"]["ragged_rows"], [])


class TestEmptyInput(unittest.TestCase):
    def test_empty_and_blank_text(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
            self.assertEqual((report["row_count"], report["column_count"]), (0, 0))
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")

        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            report["columns"][0],
            {
                "name": "a",
                "position": 1,
                "type": "string",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 0,
                "min": None,
                "max": None,
            },
        )
        self.assertIs(report["ok"], True)


class TestDialectAndErrors(unittest.TestCase):
    def test_delimiter_detection(self) -> None:
        for delimiter in (",", ";", "\t", "|"):
            report = profile_csv(f"a{delimiter}b\n1{delimiter}2\n")
            self.assertEqual(report["dialect"], {"delimiter": delimiter, "quotechar": '"'})
            self.assertEqual(report["column_count"], 2)

    def test_explicit_delimiter(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n", delimiter=",")["column_count"], 1)

    def test_type_errors(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a\n")
        with self.assertRaises(TypeError):
            profile_csv("a\n", delimiter=1)
        for value in (True, "0.5", None):
            with self.assertRaises(TypeError):
                profile_csv("a\n", high_null_threshold=value)

    def test_value_errors(self) -> None:
        for delimiter in ("", ",,", '"', "\n", "\r"):
            with self.assertRaises(ValueError):
                profile_csv("a\n", delimiter=delimiter)
        for value in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                profile_csv("a\n", high_null_threshold=value)

    def test_unterminated_quote_raises_value_error(self) -> None:
        cases = (
            ('a,b\n1,"x\n2,y\n3,z\n', 2),
            ('a,b\n1,2\n3,"x', 3),
            ('a,"b\n1,2\n', 1),
            ('a\n"', 2),
        )
        for text, line in cases:
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, f"line {line}: unterminated"):
                    profile_csv(text)

    def test_closed_quote_at_end_of_text_is_accepted(self) -> None:
        for text in ('a,b\n1,"x"', 'a,b\n1,"x\ny"\n', 'a,b\r1,"x"""\r'):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["row_count"], 1)
                self.assertIs(report["ok"], True)

    def test_unparseable_csv_raises_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            profile_csv("a\n" + "x" * 200_000 + "\n")


if __name__ == "__main__":
    unittest.main()
