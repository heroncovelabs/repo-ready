import json
import unittest

from repo_ready.csv_profiler_m23_b09 import profile_csv

NO_ANOMALIES = {
    "ragged_rows": [],
    "duplicate_headers": [],
    "high_null_columns": [],
    "type_drift": [],
}


def column(report: dict, index: int = 1) -> dict:
    return report["columns"][index - 1]


class TestTypes(unittest.TestCase):
    def test_each_type_with_bounds(self) -> None:
        report = profile_csv(
            "i,f,b,d,s\n"
            "10,1.5,true,2024-02-29,pear\n"
            "-2,2,FALSE,2023-12-31,apple\n"
            "10,1e1,True,2024-01-01,pear\n"
        )

        self.assertEqual(
            [
                (c["name"], c["type"], c["distinct_count"], c["min"], c["max"])
                for c in report["columns"]
            ],
            [
                ("i", "int", 2, -2, 10),
                ("f", "float", 3, 1.5, 10.0),
                ("b", "bool", 3, False, True),
                ("d", "iso_date", 3, "2023-12-31", "2024-02-29"),
                ("s", "string", 2, "apple", "pear"),
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], NO_ANOMALIES)
        self.assertIs(report["ok"], True)

    def test_values_that_are_strings(self) -> None:
        for value in ("2023-02-29", "2024-1-1", "nan", "inf", "1e999", " 1", "1_000", "yes"):
            with self.subTest(value=value):
                self.assertEqual(column(profile_csv(f"a\n{value}\n"))["type"], "string")

    def test_compact_date_digits_are_int(self) -> None:
        self.assertEqual(column(profile_csv("a\n20240101\n"))["type"], "int")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "b,a\n1,x\ny,2\n"

        report = profile_csv(text)

        self.assertEqual(report, profile_csv(text))
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual([c["name"] for c in report["columns"]], ["b", "a"])


class TestTypeDrift(unittest.TestCase):
    def test_mixed_types(self) -> None:
        report = profile_csv("n,d\n1,2024-01-01\n2.5,soon\nabc,2024-01-03\n4,2024-01-04\n")

        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": 1,
                    "name": "n",
                    "expected_type": "float",
                    "actual_type": "string",
                    "value": "abc",
                },
                {
                    "line": 3,
                    "column": 2,
                    "name": "d",
                    "expected_type": "iso_date",
                    "actual_type": "string",
                    "value": "soon",
                },
            ],
        )
        self.assertIs(report["ok"], False)

    def test_tie_goes_to_first_seen(self) -> None:
        self.assertEqual(profile_csv("a\nx\n1\n")["anomalies"]["type_drift"], [])
        drift = profile_csv("a\n1\nx\n")["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["value"]) for d in drift], [(3, "x")])

    def test_line_numbers_follow_multiline_fields(self) -> None:
        report = profile_csv('a,b\n1,"two\nlines"\n2,x\noops,y\n')

        self.assertEqual([d["line"] for d in report["anomalies"]["type_drift"]], [5])
        self.assertEqual(report["row_count"], 3)


class TestStructure(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n4,5,6\n\n7,8\n")

        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected_fields": 2, "actual_fields": 1},
                {"line": 4, "expected_fields": 2, "actual_fields": 3},
                {"line": 5, "expected_fields": 2, "actual_fields": 0},
            ],
        )
        self.assertEqual(report["row_count"], 5)
        self.assertEqual(column(report, 2)["null_count"], 2)
        self.assertEqual(column(report, 2)["max"], 8)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,id\n1,a,2,b,3\n")

        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 1, "columns": [1, 3, 5]},
                {"name": "name", "line": 1, "columns": [2, 4]},
            ],
        )
        self.assertEqual([c["min"] for c in report["columns"]], [1, "a", 2, "b", 3])
        self.assertIs(report["ok"], False)

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n,1\n,\nx,3\n")

        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": 1, "name": "a", "null_rate": 2 / 3, "lines": [2, 3]}],
        )
        self.assertEqual(column(report, 2)["null_rate"], 1 / 3)

    def test_threshold_is_strict(self) -> None:
        text = "a\n1\n\n"

        self.assertEqual(column(profile_csv(text))["null_rate"], 0.5)
        self.assertEqual(profile_csv(text)["anomalies"]["high_null_columns"], [])
        lowered = profile_csv(text, null_threshold=0.49)
        self.assertEqual(lowered["anomalies"]["high_null_columns"][0]["lines"], [3])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        self.assertEqual(
            profile_csv(""),
            {
                "dialect": {"delimiter": ",", "quotechar": '"', "line_terminator": None},
                "row_count": 0,
                "columns": [],
                "anomalies": NO_ANOMALIES,
                "ok": True,
            },
        )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")

        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            column(report),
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


class TestDialect(unittest.TestCase):
    def test_delimiter_and_terminator_detection(self) -> None:
        for delimiter in (",", ";", "\t", "|"):
            for terminator in ("\n", "\r\n", "\r"):
                with self.subTest(delimiter=delimiter, terminator=terminator):
                    text = f"a{delimiter}b{terminator}1{delimiter}2{terminator}"
                    report = profile_csv(text)
                    self.assertEqual(report["dialect"]["delimiter"], delimiter)
                    self.assertEqual(report["dialect"]["line_terminator"], terminator)
                    self.assertEqual(column(report, 2)["min"], 2)

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a,b\n1,2\n", delimiter=";")

        self.assertEqual([c["name"] for c in report["columns"]], ["a,b"])


class TestErrors(unittest.TestCase):
    def test_wrong_types(self) -> None:
        for kwargs in ({"delimiter": 1}, {"null_threshold": True}, {"null_threshold": "0"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                profile_csv("a\n", **kwargs)
        with self.assertRaises(TypeError):
            profile_csv(b"a\n")

    def test_bad_values(self) -> None:
        for kwargs in (
            {"delimiter": ""},
            {"delimiter": ",,"},
            {"delimiter": '"'},
            {"delimiter": "\n"},
            {"null_threshold": -0.1},
            {"null_threshold": 1.1},
            {"null_threshold": float("nan")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                profile_csv("a\n", **kwargs)

    def test_unterminated_quote(self) -> None:
        for text, line in (
            ('a,b\n1,"oops\n2,3,4\n5\n', 2),
            ('a,b\n1,2\n3,"', 3),
            ('"a,b\n1,2\n', 1),
            ('a\n"x""\n', 2),
        ):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, f"line {line}: unterminated"):
                    profile_csv(text)

    def test_closed_quotes_at_end_of_text_are_accepted(self) -> None:
        for text in ('a\n"x"', 'a\n"x\ny"\r', 'a\n"x"""\n', 'a\n"b"c\n', 'a\nb"c'):
            with self.subTest(text=text):
                self.assertEqual(profile_csv(text)["row_count"], 1)

    def test_csv_error_becomes_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            profile_csv("a\n" + "x" * 200_000 + "\n")


if __name__ == "__main__":
    unittest.main()
