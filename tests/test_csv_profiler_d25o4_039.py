import json
import unittest

from repo_ready.csv_profiler_d25o4_039 import profile_csv

NO_ANOMALIES = {
    "ragged_rows": [],
    "duplicate_headers": [],
    "high_null_columns": [],
    "type_drift": [],
}


def summary(report: dict) -> list[tuple]:
    return [(c["name"], c["type"], c["min"], c["max"]) for c in report["columns"]]


class TestTypes(unittest.TestCase):
    def test_every_type_with_bounds_in_column_order(self) -> None:
        report = profile_csv(
            "z,f,b,d,s\n"
            "10,1,TRUE,2024-02-29,pear\n"
            "-2,2.5,false,2023-12-31,apple\n"
        )

        self.assertEqual(
            summary(report),
            [
                ("z", "int", -2, 10),
                ("f", "float", 1.0, 2.5),
                ("b", "bool", False, True),
                ("d", "iso_date", "2023-12-31", "2024-02-29"),
                ("s", "string", "apple", "pear"),
            ],
        )
        self.assertEqual(report["anomalies"], NO_ANOMALIES)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_invalid_dates_and_non_finite_numbers_are_strings(self) -> None:
        for value in ("2023-02-29", "2024-13-01", "2024/01/01", "nan", "inf", "1e999", " 1"):
            with self.subTest(value=value):
                report = profile_csv(f"a\n{value}\n")
                self.assertEqual(report["columns"][0]["type"], "string")

    def test_compact_date_digits_are_int(self) -> None:
        report = profile_csv("a\n20240101\n")

        self.assertEqual(summary(report), [("a", "int", 20240101, 20240101)])

    def test_null_rate_and_distinct_count(self) -> None:
        report = profile_csv("a,b\n1,x\n,x\n1,y\n2,y\n", high_null_threshold=0.5)
        first = report["columns"][0]

        self.assertEqual(first["null_count"], 1)
        self.assertEqual(first["null_rate"], 0.25)
        self.assertEqual(first["distinct_count"], 2)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_high_null_at_threshold_and_all_null_column(self) -> None:
        report = profile_csv("a,b,c\n1,,\n2,3,\n")

        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [
                {"column": 2, "name": "b", "null_rate": 0.5},
                {"column": 3, "name": "c", "null_rate": 1.0},
            ],
        )
        self.assertEqual(summary(report)[2], ("c", "string", None, None))


class TestAnomalies(unittest.TestCase):
    def test_mixed_types_report_drift_lines(self) -> None:
        report = profile_csv("n,d\n1,2024-01-01\nabc,2024-01-02\n2.5,soon\n3,2024-01-03\n")

        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["columns"][0]["dominant_type"], "float")
        self.assertEqual(
            [
                (e["line"], e["column"], e["expected"], e["actual"], e["value"])
                for e in report["anomalies"]["type_drift"]
            ],
            [(3, 1, "float", "string", "abc"), (4, 2, "iso_date", "string", "soon")],
        )

    def test_float_in_int_column_widens_without_drift(self) -> None:
        report = profile_csv("n\n1\n2\n2.5\n")

        self.assertEqual(report["columns"][0]["type"], "float")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_tie_goes_to_first_seen_kind(self) -> None:
        drift = profile_csv("n\n1\nx\n")["anomalies"]["type_drift"]

        self.assertEqual([(e["line"], e["expected"]) for e in drift], [(3, "int")])

    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n")

        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 0},
                {"line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(report["columns"][2]["null_count"], 2)

    def test_line_numbers_with_multiline_fields_and_crlf(self) -> None:
        report = profile_csv('\r\na,b\r\n1,"x\r\ny"\r\n2\r\n')

        self.assertEqual(
            report["anomalies"]["ragged_rows"], [{"line": 5, "expected": 2, "actual": 1}]
        )

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,id\n1,a,2,b,3\n")

        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 1, "name": "id", "columns": [1, 3, 5]},
                {"line": 1, "name": "name", "columns": [2, 4]},
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])


class TestInputs(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["column_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")

        self.assertEqual(report["column_count"], 2)
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_blank_line_in_single_column_is_null(self) -> None:
        report = profile_csv("a\n1\n\n")

        self.assertEqual(report["columns"][0]["null_count"], 1)
        self.assertEqual(report["anomalies"]["ragged_rows"], [])

    def test_delimiter_detection_and_override(self) -> None:
        for delimiter in (",", ";", "\t", "|"):
            with self.subTest(delimiter=delimiter):
                report = profile_csv(f"a{delimiter}b\n1{delimiter}2\n")
                self.assertEqual(report["dialect"]["delimiter"], delimiter)
                self.assertEqual(report["column_count"], 2)
        self.assertEqual(profile_csv("a;b\n", delimiter=",")["column_count"], 1)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a\n")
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

    def test_unterminated_quote_raises_with_start_line(self) -> None:
        cases = (
            ('a,b\n1,"x\n2,3\n4\n', 2),
            ('a,b\n1,2\n3,"', 3),
            ('a;b\n1;"x\n2;3\n', 2),
            ('"a,b\n1,2\n', 1),
            ('a\n"x', 2),
        )
        for text, line in cases:
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, f"unterminated.*line {line}$"):
                    profile_csv(text)

    def test_closed_quote_at_end_of_input_is_accepted(self) -> None:
        for text in ('a,b\n1,"x"', 'a,b\n1,"x\n"\n', 'a,b\n1,""'):
            with self.subTest(text=text):
                self.assertEqual(profile_csv(text)["row_count"], 1)

    def test_oversized_field_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n" + "x" * 200_000 + "\n", delimiter=",")


if __name__ == "__main__":
    unittest.main()
