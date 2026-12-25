import json
import unittest

from repo_ready.csv_profiler_d24e1_084 import CSVProfileError, profile_csv

NO_ANOMALIES = {
    "ragged_rows": [],
    "duplicate_headers": [],
    "high_null_columns": [],
    "type_drift": [],
}


def column_types(report: dict) -> list[str]:
    return [column["type"] for column in report["columns"]]


class TestSchema(unittest.TestCase):
    def test_types_bounds_nulls_and_distinct(self) -> None:
        text = (
            "i,f,b,d,s\n"
            "10,1,true,2024-02-29,pear\n"
            "-2,2.5,FALSE,2023-12-31,apple\n"
            "10,,True,,apple\n"
            "9,-1e1,false,2024-01-01,Zed\n"
        )

        report = profile_csv(text)

        self.assertEqual(column_types(report), ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual(
            [(c["min"], c["max"]) for c in report["columns"]],
            [
                (-2, 10),
                (-10.0, 2.5),
                (False, True),
                ("2023-12-31", "2024-02-29"),
                ("Zed", "pear"),
            ],
        )
        self.assertEqual([c["distinct_count"] for c in report["columns"]], [3, 3, 4, 3, 3])
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.25, 0.0, 0.25, 0.0])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_invalid_dates_and_non_finite_numbers_are_strings(self) -> None:
        for value in ("2023-02-29", "2024-13-01", "2024-1-01", "nan", "inf", "1e999", " 1", "1_000"):
            with self.subTest(value=value):
                self.assertEqual(column_types(profile_csv(f"a\n{value}\n")), ["string"])

    def test_compact_date_is_int(self) -> None:
        self.assertEqual(column_types(profile_csv("a\n20240101\n")), ["int"])

    def test_huge_integer_is_not_int(self) -> None:
        report = profile_csv("a\n" + "9" * 400 + "\n")

        self.assertEqual(column_types(report), ["string"])


class TestTypeDrift(unittest.TestCase):
    def test_mixed_types_report_exact_lines_in_column_order(self) -> None:
        text = "n,d\n1,2024-01-01\nx,2024-01-02\n3,5\n4,2024-01-04\ntrue,2024-01-05\n"

        report = profile_csv(text)

        self.assertEqual(column_types(report), ["string", "string"])
        self.assertEqual(
            [
                (e["column"], e["line"], e["value"], e["expected_type"], e["actual_type"])
                for e in report["anomalies"]["type_drift"]
            ],
            [
                (1, 3, "x", "int", "string"),
                (1, 6, "true", "int", "bool"),
                (2, 4, "5", "iso_date", "int"),
            ],
        )

    def test_int_and_float_do_not_drift(self) -> None:
        report = profile_csv("a\n1\n2.5\n3\n")

        self.assertEqual(column_types(report), ["float"])
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_tie_goes_to_first_seen_kind(self) -> None:
        drift = profile_csv("a\ntrue\n1\n")["anomalies"]["type_drift"]

        self.assertEqual([(e["line"], e["expected_type"]) for e in drift], [(3, "bool")])

    def test_string_majority_has_no_drift(self) -> None:
        report = profile_csv("a\nx\ny\n1\n")

        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_line_numbers_after_multiline_field(self) -> None:
        text = 'a,b\r\n1,"x\r\ny"\r\n2,z\r\noops,w\r\n'

        drift = profile_csv(text)["anomalies"]["type_drift"]

        self.assertEqual([e["line"] for e in drift], [5])


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_are_reported_and_excluded(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n\n4,5,x\n6,7\n")

        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected_fields": 2, "actual_fields": 1},
                {"line": 4, "expected_fields": 2, "actual_fields": 0},
                {"line": 5, "expected_fields": 2, "actual_fields": 3},
            ],
        )
        self.assertEqual(report["row_count"], 5)
        self.assertEqual(column_types(report), ["int", "int"])
        self.assertEqual(report["columns"][0]["max"], 6)

    def test_blank_line_is_null_in_single_column(self) -> None:
        report = profile_csv("a\n1\n\n")

        self.assertEqual(report["anomalies"]["ragged_rows"], [])
        self.assertEqual(report["columns"][0]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,id\n1,a,2,b,3\n")

        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "columns": [1, 3, 5], "line": 2},
                {"name": "name", "columns": [2, 4], "line": 2},
            ],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id", "name", "id"])

    def test_high_null_threshold_is_inclusive(self) -> None:
        text = "a,b,c\n,1,\n2,3,\n"

        default = profile_csv(text)["anomalies"]["high_null_columns"]
        strict = profile_csv(text, high_null_threshold=1)["anomalies"]["high_null_columns"]

        self.assertEqual([(e["column"], e["null_rate"]) for e in default], [(1, 0.5), (3, 1.0)])
        self.assertEqual([e["name"] for e in strict], ["c"])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_and_blank_text(self) -> None:
        for text in ("", "\n\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n", high_null_threshold=0)

        self.assertEqual(
            report["columns"][0],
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
        self.assertEqual(report["anomalies"], NO_ANOMALIES)


class TestDialectAndErrors(unittest.TestCase):
    def test_delimiter_detection(self) -> None:
        for delimiter in (",", ";", "\t", "|"):
            with self.subTest(delimiter=delimiter):
                report = profile_csv(f"a{delimiter}b\n1{delimiter}2\n")
                self.assertEqual(report["dialect"], {"delimiter": delimiter, "quotechar": '"'})
                self.assertEqual(column_types(report), ["int", "int"])

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a,b;c\n", delimiter=";")

        self.assertEqual([c["name"] for c in report["columns"]], ["a,b", "c"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "a,a\n1,\nx,2024-01-01\n3\n"
        first = profile_csv(text)

        self.assertEqual(first, profile_csv(text))
        self.assertEqual(json.loads(json.dumps(first, allow_nan=False)), first)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a\n")
        with self.assertRaises(TypeError):
            profile_csv("a\n", delimiter=1)
        for delimiter in ("", ",,", '"', "\n", "\r"):
            with self.assertRaises(ValueError):
                profile_csv("a\n", delimiter=delimiter)
        for threshold in (True, "0.5", None):
            with self.assertRaises(TypeError):
                profile_csv("a\n", high_null_threshold=threshold)
        for threshold in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                profile_csv("a\n", high_null_threshold=threshold)

    def test_malformed_quoting_reports_starting_line(self) -> None:
        for text in (
            'a,b\n1,"x\n2\n3,4,5\n',
            'a,b\n1,"x\n2\n3,"y"\n',
            'a,b\n1,"x"y\n',
        ):
            with self.subTest(text=text):
                with self.assertRaisesRegex(CSVProfileError, "^line 2: "):
                    profile_csv(text)

    def test_unterminated_quote_in_header(self) -> None:
        with self.assertRaisesRegex(CSVProfileError, "^line 1: "):
            profile_csv('a,"b\n1,2\n')

    def test_unparseable_text(self) -> None:
        with self.assertRaises(CSVProfileError):
            profile_csv("a\n" + "x" * 200_000 + "\n")


if __name__ == "__main__":
    unittest.main()
