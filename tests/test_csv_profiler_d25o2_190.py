import json
import unittest

from repo_ready.csv_profiler_d25o2_190 import profile_csv

NO_ANOMALIES = {"ragged_rows": [], "duplicate_headers": [], "high_null_columns": [], "type_drift": []}


def column(values: list[str], **kwargs: object) -> dict:
    """Profile ``values`` as the first column of a two-column document."""
    text = "value,row\n" + "".join(f"{value},r\n" for value in values)
    return profile_csv(text, **kwargs)["columns"][0]


class TestTypes(unittest.TestCase):
    def assert_column(self, values: list[str], column_type: str, low: object, high: object) -> None:
        profile = column(values)
        self.assertEqual((profile["type"], profile["min"], profile["max"]), (column_type, low, high))
        self.assertIs(type(profile["min"]), type(low))
        self.assertIs(type(profile["max"]), type(high))

    def test_each_type_with_bounds(self) -> None:
        self.assert_column(["10", "9", "-3", "+4"], "int", -3, 10)
        self.assert_column(["1.5", ".25", "1e3"], "float", 0.25, 1000.0)
        self.assert_column(["true", "FALSE"], "bool", False, True)
        self.assert_column(["2024-02-29", "1999-12-31"], "iso_date", "1999-12-31", "2024-02-29")
        self.assert_column(["pear", "apple"], "string", "apple", "pear")

    def test_int_and_float_widen_to_float_without_drift(self) -> None:
        report = profile_csv("a,b\n1,x\n2.5,y\n3,z\n")

        self.assertEqual(report["columns"][0]["type"], "float")
        self.assertEqual((report["columns"][0]["min"], report["columns"][0]["max"]), (1.0, 3.0))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_lookalikes_are_strings(self) -> None:
        for value in ("007", "1_000", "2023-02-29", "20240101", "2024-1-2", "1e999", "inf", "yes", "٣", "9" * 5000):
            expected = "int" if value == "20240101" else "string"
            with self.subTest(value=value[:20]):
                self.assertEqual(column([value])["type"], expected)

    def test_no_majority_is_string(self) -> None:
        report = profile_csv("a,b\n1,x\ntrue,x\n2024-01-01,x\nword,x\n")

        profile = report["columns"][0]
        self.assertEqual(profile["type"], "string")
        self.assertEqual(profile["type_counts"], {"int": 1, "float": 0, "bool": 1, "iso_date": 1, "string": 1})
        self.assertEqual((profile["min"], profile["max"]), ("1", "word"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_nulls_and_distinct_counts(self) -> None:
        profile = column(["1", "", "NULL", "1", " 2 ", "n/a"])

        self.assertEqual(profile["type"], "int")
        self.assertEqual(profile["null_count"], 3)
        self.assertEqual(profile["null_rate"], 0.5)
        self.assertEqual(profile["distinct_count"], 2)

    def test_distinct_counts_compare_typed_values(self) -> None:
        for values, expected in (
            (["true", "TRUE", "True", "false"], 2),
            (["1", "+1", "2"], 2),
            (["1", "1.0", "1.50", "1.5"], 2),
            (["a", "A", "a"], 2),
            (["1", "1", "2", "x", "x"], 3),
        ):
            with self.subTest(values=values):
                self.assertEqual(column(values)["distinct_count"], expected)

    def test_null_rate_is_rounded(self) -> None:
        self.assertEqual(column(["1", "2", ""])["null_rate"], 0.333333)

    def test_custom_null_values(self) -> None:
        profile = column(["-", "", "NA"], null_values=["-"])

        self.assertEqual((profile["null_count"], profile["min"]), (2, "NA"))

    def test_all_null_column(self) -> None:
        profile = column(["", ""])

        self.assertEqual((profile["type"], profile["min"], profile["max"]), ("string", None, None))
        self.assertEqual((profile["null_rate"], profile["distinct_count"]), (1.0, 0))


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n\n4,5,6\n")

        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 2, "actual": 1}, {"line": 5, "expected": 2, "actual": 3}],
        )
        self.assertEqual(report["blank_lines"], [4])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["columns"][1]["null_count"], 1)
        self.assertIs(report["ok"], False)

    def test_line_numbers_account_for_quoted_line_breaks(self) -> None:
        for newline in ("\n", "\r\n", "\r"):
            with self.subTest(newline=newline):
                lines = ["", "id,note", '1,"two', "", 'lines"', "2,x", "bad,y", '3,"p', 'q",extra', "4"]
                report = profile_csv(newline.join(lines))

                self.assertEqual(report["header_line"], 2)
                self.assertEqual(report["blank_lines"], [1])
                self.assertEqual([entry["line"] for entry in report["anomalies"]["ragged_rows"]], [8, 10])
                self.assertEqual([entry["line"] for entry in report["anomalies"]["type_drift"]], [7])
                self.assertEqual(report["dialect"]["line_terminator"], newline)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name, id ,ID,name,id\n1,a,2,3,b,4\n")

        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"line": 2, "name": "id", "indexes": [0, 2, 5]}, {"line": 2, "name": "name", "indexes": [1, 4]}],
        )
        self.assertEqual([item["min"] for item in report["columns"]], [1, "a", 2, 3, "b", 4])

    def test_high_null_columns(self) -> None:
        text = "a,b,c\n1,,\n2,x,\n3,,\n4,y,\n"

        self.assertEqual(
            profile_csv(text)["anomalies"]["high_null_columns"],
            [{"index": 1, "column": "b", "null_rate": 0.5}, {"index": 2, "column": "c", "null_rate": 1.0}],
        )
        strict = profile_csv(text, null_threshold=0.75)["anomalies"]["high_null_columns"]
        self.assertEqual([entry["column"] for entry in strict], ["c"])

    def test_type_drift_is_sorted_by_line_then_column(self) -> None:
        report = profile_csv("n,day\n1,2024-01-01\n2,2024-13-01\nx,7\n3,2024-01-02\n4,2024-01-03\n")

        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 3,
                    "index": 1,
                    "column": "day",
                    "value": "2024-13-01",
                    "expected": "iso_date",
                    "actual": "string",
                },
                {"line": 4, "index": 0, "column": "n", "value": "x", "expected": "int", "actual": "string"},
                {"line": 4, "index": 1, "column": "day", "value": "7", "expected": "iso_date", "actual": "int"},
            ],
        )
        self.assertEqual((report["columns"][0]["min"], report["columns"][0]["max"]), (1, 4))


class TestDialect(unittest.TestCase):
    def test_delimiters(self) -> None:
        for delimiter in (",", "\t", ";", "|"):
            with self.subTest(delimiter=delimiter):
                report = profile_csv(f'a{delimiter}b\n1{delimiter}"x, y; z"\n')

                self.assertEqual(report["dialect"]["delimiter"], delimiter)
                self.assertEqual(report["columns"][1]["min"], "x, y; z")
                self.assertIs(report["ok"], True)

    def test_single_quotes(self) -> None:
        report = profile_csv("a,b\n1,'x,y'\n")

        self.assertEqual(report["dialect"]["quotechar"], "'")
        self.assertEqual(report["columns"][1]["min"], "x,y")

    def test_apostrophes_are_not_quotes(self) -> None:
        self.assertEqual(profile_csv("a,b\n1,it's\n")["dialect"]["quotechar"], '"')

    def test_single_column_and_explicit_delimiter(self) -> None:
        self.assertEqual(profile_csv("a\n1\n2\n")["column_count"], 1)
        self.assertEqual(profile_csv("a:b\n1:2\n", delimiter=":")["column_count"], 2)

    def test_byte_order_mark_is_ignored(self) -> None:
        self.assertEqual(profile_csv('\ufeff"a",b\n1,2\n')["columns"][0]["name"], "a")


class TestReport(unittest.TestCase):
    def test_full_report(self) -> None:
        self.assertEqual(
            profile_csv("id\n1\n2\n"),
            {
                "dialect": {"delimiter": ",", "quotechar": '"', "line_terminator": "\n"},
                "header_line": 1,
                "row_count": 2,
                "column_count": 1,
                "blank_lines": [],
                "columns": [
                    {
                        "index": 0,
                        "name": "id",
                        "type": "int",
                        "type_counts": {"int": 2, "float": 0, "bool": 0, "iso_date": 0, "string": 0},
                        "null_count": 0,
                        "null_rate": 0.0,
                        "distinct_count": 2,
                        "min": 1,
                        "max": 2,
                    }
                ],
                "anomalies": NO_ANOMALIES,
                "ok": True,
            },
        )

    def test_empty_inputs(self) -> None:
        for text, blank_lines in (("", []), ("\ufeff", []), ("\n\n", [1, 2])):
            with self.subTest(text=text):
                report = profile_csv(text)

                self.assertIsNone(report["header_line"])
                self.assertEqual((report["row_count"], report["columns"]), (0, []))
                self.assertEqual(report["blank_lines"], blank_lines)
                self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_header_only(self) -> None:
        report = profile_csv("b,a")

        self.assertEqual([item["name"] for item in report["columns"]], ["b", "a"])
        self.assertEqual([item["null_rate"] for item in report["columns"]], [0.0, 0.0])
        self.assertIsNone(report["dialect"]["line_terminator"])
        self.assertIs(report["ok"], True)

    def test_deterministic_json_in_column_order(self) -> None:
        text = "z,a,z,m\n1,2024-01-01,true,1.5\nx,,false\n3,2024-01-02,true,2,9\n"

        first = profile_csv(text)

        encoded = json.dumps(first, allow_nan=False)
        self.assertEqual(encoded, json.dumps(profile_csv(text), allow_nan=False))
        self.assertEqual(json.loads(encoded), first)
        self.assertEqual([item["index"] for item in first["columns"]], [0, 1, 2, 3])
        self.assertEqual([item["name"] for item in first["columns"]], ["z", "a", "z", "m"])

    def test_invalid_arguments(self) -> None:
        for kwargs in (
            {"delimiter": 1},
            {"null_threshold": True},
            {"null_threshold": "1"},
            {"null_values": "NA"},
            {"null_values": [None]},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                profile_csv("a,b\n", **kwargs)
        for kwargs in ({"delimiter": ""}, {"delimiter": '"'}, {"null_threshold": 0}, {"null_threshold": 1.1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                profile_csv("a,b\n", **kwargs)
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n")

    def test_unparsable_record_names_its_line(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            profile_csv("a,b\n1," + "x" * 200_000 + "\n")


if __name__ == "__main__":
    unittest.main()
