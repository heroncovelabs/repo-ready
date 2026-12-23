import json
import unittest

from repo_ready.csv_profiler_m23_b09 import profile_csv


class TestTypesAndStats(unittest.TestCase):
    def test_infers_every_type_with_stats(self) -> None:
        report = profile_csv(
            "id,price,active,day,name\n"
            "1,2.5,true,2024-02-29,bob\n"
            "2,3,No,2023-01-01,alice\n"
            "2,NULL,yes,,bob\n"
        )

        summary = [
            (c["name"], c["type"], c["null_count"], c["distinct_count"], c["min"], c["max"])
            for c in report["columns"]
        ]
        self.assertEqual(
            summary,
            [
                ("id", "int", 0, 2, 1, 2),
                ("price", "float", 1, 2, 2.5, 3.0),
                ("active", "bool", 0, 3, None, None),
                ("day", "iso_date", 1, 2, "2023-01-01", "2024-02-29"),
                ("name", "string", 0, 2, "alice", "bob"),
            ],
        )
        self.assertEqual(report["columns"][1]["null_rate"], 0.333333)
        self.assertIs(report["ok"], True)

    def test_mixed_types_report_drift_lines(self) -> None:
        report = profile_csv("n,d\n1,2024-01-01\nx,2024-02-30\n3,2024-03-01\n")

        self.assertEqual([c["type"] for c in report["columns"]], ["int", "iso_date"])
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 3, "column": 1, "name": "n", "expected": "int", "actual": "string", "value": "x"},
                {
                    "line": 3,
                    "column": 2,
                    "name": "d",
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "2024-02-30",
                },
            ],
        )
        self.assertEqual((report["columns"][0]["min"], report["columns"][0]["max"]), (1, 3))

    def test_no_majority_is_string_without_drift(self) -> None:
        report = profile_csv("v\n1\nabc\n")

        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_unrepresentable_numbers_are_strings(self) -> None:
        report = profile_csv(f"a,b\n1e999,{'9' * 5000}\n")

        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        json.dumps(report, allow_nan=False)


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_use_physical_line_numbers(self) -> None:
        report = profile_csv('a,b\n"multi\nline",1\n\nshort\nx,2,extra\n')

        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 5, "expected": 2, "actual": 1}, {"line": 6, "expected": 2, "actual": 3}],
        )
        self.assertEqual(report["blank_lines"], [4])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["columns"][1]["null_count"], 1)
        self.assertIs(report["ok"], False)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id\n1,a,2\n")

        self.assertEqual(
            report["anomalies"]["duplicate_headers"], [{"line": 2, "name": "id", "columns": [1, 3]}]
        )
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3])

    def test_high_null_columns_and_threshold(self) -> None:
        text = "a,b\n1,\n2,n/a\n3,4\n"

        self.assertEqual(
            profile_csv(text)["anomalies"]["high_null_columns"],
            [{"column": 2, "name": "b", "null_rate": 0.666667}],
        )
        self.assertEqual(profile_csv(text, high_null_threshold=0.7)["anomalies"]["high_null_columns"], [])

    def test_blank_line_in_single_column_is_null(self) -> None:
        report = profile_csv("a\n1\n\n2\n")

        self.assertEqual((report["row_count"], report["columns"][0]["null_count"]), (3, 1))


class TestInputsAndDialect(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\ufeff", "\n\n"):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
            self.assertEqual((report["row_count"], report["columns"]), (0, []))
            self.assertIs(report["ok"], True)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")

        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        self.assertIs(report["ok"], True)

    def test_detects_delimiters(self) -> None:
        for delimiter in (",", ";", "\t", "|"):
            text = delimiter.join("ab") + "\r\n" + delimiter.join("12") + "\r\n"
            self.assertEqual(
                profile_csv(text)["dialect"],
                {"delimiter": delimiter, "quotechar": '"', "line_terminator": "\r\n"},
            )

    def test_semicolon_with_decimal_commas(self) -> None:
        report = profile_csv("a;b\n1,5;2,5\n3,1;4,2\n")

        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["column_count"], 2)

    def test_single_quotes(self) -> None:
        report = profile_csv("'a','b'\n'x,y','z'\n")

        self.assertEqual(report["dialect"]["quotechar"], "'")
        self.assertEqual(report["columns"][0]["max"], "x,y")

    def test_deterministic_and_serializable(self) -> None:
        text = "z,a\n1,x\n2\n"
        first = profile_csv(text)

        self.assertEqual(json.dumps(first), json.dumps(profile_csv(text)))
        self.assertEqual(json.loads(json.dumps(first)), first)
        self.assertEqual([c["name"] for c in first["columns"]], ["z", "a"])

    def test_invalid_input(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b")
        with self.assertRaisesRegex(ValueError, "line 2"):
            profile_csv('a,b\n"open,1\n')
        with self.assertRaises(ValueError):
            profile_csv("a", delimiter="ab")
        with self.assertRaises(ValueError):
            profile_csv("a", high_null_threshold=2)


if __name__ == "__main__":
    unittest.main()
