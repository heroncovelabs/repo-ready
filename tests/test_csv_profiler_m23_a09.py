import json
import unittest

from repo_ready.csv_profiler_m23_a09 import detect_dialect, profile_csv, profile_to_json


def column_types(report: dict) -> list[str]:
    return [column["type"] for column in report["columns"]]


class TestDialect(unittest.TestCase):
    def test_detects_delimiters(self) -> None:
        for delimiter in (",", ";", "\t", "|"):
            text = delimiter.join("abc") + "\n" + delimiter.join("123") + "\n"
            self.assertEqual(detect_dialect(text)["delimiter"], delimiter)

    def test_decimal_commas_do_not_win_over_semicolon(self) -> None:
        dialect = detect_dialect("name;price\nx;1,5\ny;2,5\n")

        self.assertEqual(dialect["delimiter"], ";")

    def test_single_quotes_and_crlf(self) -> None:
        text = "name,note\r\n'a','x, y'\r\n'b','z'\r\n"

        self.assertEqual(
            detect_dialect(text),
            {"delimiter": ",", "quotechar": "'", "line_terminator": "\r\n"},
        )
        self.assertEqual(profile_csv(text)["column_count"], 2)

    def test_explicit_delimiter_is_used(self) -> None:
        report = profile_csv("a;b\n1;2\n", delimiter=",")

        self.assertEqual(report["column_count"], 1)


class TestSchema(unittest.TestCase):
    def test_types_nulls_distinct_and_bounds(self) -> None:
        text = (
            "id,score,active,joined,name\n"
            "3,1.5,true,2024-03-01,bob\n"
            "1,2,No,2023-12-31,alice\n"
            "2,NA,yes,,bob\n"
        )

        report = profile_csv(text)

        self.assertEqual(
            column_types(report), ["int", "float", "bool", "iso_date", "string"]
        )
        self.assertEqual(
            [(c["min"], c["max"]) for c in report["columns"]],
            [
                (1, 3),
                (1.5, 2.0),
                (False, True),
                ("2023-12-31", "2024-03-01"),
                ("alice", "bob"),
            ],
        )
        self.assertEqual([c["null_count"] for c in report["columns"]], [0, 1, 0, 1, 0])
        self.assertEqual(report["columns"][1]["null_rate"], 0.333333)
        self.assertEqual([c["distinct_count"] for c in report["columns"]], [3, 2, 3, 2, 2])
        self.assertIs(report["ok"], True)

    def test_invalid_dates_leading_zeros_and_non_finite_are_strings(self) -> None:
        report = profile_csv("d,zip,n\n2023-02-29,007,1e999\n2024-13-01,010,inf\n")

        self.assertEqual(column_types(report), ["string", "string", "string"])

    def test_iso_date_drift(self) -> None:
        report = profile_csv("d\n2024-02-29\n2024-01-01\n01/02/2024\n")

        self.assertEqual(column_types(report), ["iso_date"])
        self.assertEqual(report["columns"][0]["max"], "2024-02-29")
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 4)

    def test_mixed_types_report_drift_rows(self) -> None:
        report = profile_csv("n,m\n1,a\n2,1\noops,true\n4,2.5\n")

        self.assertEqual(column_types(report), ["int", "string"])
        self.assertEqual((report["columns"][0]["min"], report["columns"][0]["max"]), (1, 4))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": 1,
                    "name": "n",
                    "expected": "int",
                    "actual": "string",
                    "value": "oops",
                }
            ],
        )


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_use_physical_line_numbers(self) -> None:
        text = 'a,b\n"multi\nline",1\n\nshort\nx,2,extra\n'

        report = profile_csv(text)

        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 5, "expected": 2, "actual": 1},
                {"line": 6, "expected": 2, "actual": 3},
            ],
        )
        self.assertEqual(report["row_count"], 3)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id\n1,a,2\n")

        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "columns": [1, 3], "line": 2}],
        )
        self.assertIs(report["ok"], False)

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,null\n3,x\n")

        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": 2, "name": "b", "null_rate": 0.666667, "lines": [2, 3]}],
        )
        self.assertTrue(profile_csv("a,b\n1,\n2,x\n3,y\n")["ok"])

    def test_blank_line_is_null_in_single_column(self) -> None:
        report = profile_csv("a\n1\n\n2\n")

        self.assertEqual(report["columns"][0]["null_count"], 1)
        self.assertEqual(report["row_count"], 3)


class TestInputs(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\ufeff"):
            report = profile_csv(text)
            self.assertEqual((report["row_count"], report["columns"]), (0, []))
            self.assertIs(report["ok"], True)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")

        self.assertEqual(report["column_count"], 2)
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertIsNone(report["columns"][0]["min"])
        self.assertIs(report["ok"], True)

    def test_without_header(self) -> None:
        report = profile_csv("1,2\n3,4\n", has_header=False)

        self.assertEqual([c["name"] for c in report["columns"]], ["column_1", "column_2"])
        self.assertEqual(report["row_count"], 2)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b")
        for threshold in (0, 1.5):
            with self.assertRaises(ValueError):
                profile_csv("a\n1\n", high_null_threshold=threshold)

    def test_unterminated_quote_raises_with_line(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 3"):
            profile_csv('a,b\n1,2\n3,"open\n4,5\n')

    def test_json_is_deterministic_and_keeps_column_order(self) -> None:
        text = "z,a\n1,2\n"

        first = profile_to_json(text)

        self.assertEqual(first, profile_to_json(text))
        self.assertEqual(json.loads(first), profile_csv(text))
        self.assertEqual([c["name"] for c in json.loads(first)["columns"]], ["z", "a"])


if __name__ == "__main__":
    unittest.main()
