import json
import unittest

from repo_ready.csv_profiler_d26o7a_151 import profile_csv, render_json

NO_ANOMALIES = {"ragged_rows": [], "duplicate_headers": [], "high_null_columns": [], "type_drift": []}


def column(values: list[str], **options: object) -> dict:
    """Profile ``values`` as the second column, so that empty cells keep their row."""
    text = "id,v\n" + "".join(f"{index},{value}\n" for index, value in enumerate(values))
    return profile_csv(text, **options)["columns"][1]


class TestTypes(unittest.TestCase):
    def test_every_type_with_bounds(self) -> None:
        report = profile_csv(
            "i,f,b,d,s\n"
            "10,1.5,true,2024-02-29,pear\n"
            "-2,3,FALSE,2023-12-31,apple\n"
            "9,-1e2,true,2024-01-01,fig\n"
        )
        self.assertEqual(
            [(c["name"], c["type"], c["min"], c["max"], c["distinct_count"]) for c in report["columns"]],
            [
                ("i", "int", -2, 10, 3),
                ("f", "float", -100.0, 3.0, 3),
                ("b", "bool", False, True, 2),
                ("d", "iso_date", "2023-12-31", "2024-02-29", 3),
                ("s", "string", "apple", "pear", 3),
            ],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_nulls_and_distinct_values(self) -> None:
        profile = column(["7", "", "NULL", "7", "n/a", "8"])
        self.assertEqual(profile["type"], "int")
        self.assertEqual((profile["null_count"], profile["null_rate"], profile["distinct_count"]), (3, 0.5, 2))
        self.assertEqual(column(["", "1", "2"])["null_rate"], 0.333333)

    def test_all_null_column(self) -> None:
        profile = column(["", "na"])
        self.assertEqual((profile["type"], profile["min"], profile["max"]), ("string", None, None))
        self.assertEqual((profile["null_rate"], profile["distinct_count"]), (1.0, 0))

    def test_invalid_or_loose_dates_are_strings(self) -> None:
        for value in ("2023-02-29", "2024-13-01", "20240101", "2024-1-1", "2024-01-01T00:00:00"):
            with self.subTest(value=value):
                self.assertNotEqual(column([value])["type"], "iso_date")

    def test_unrepresentable_numbers_are_strings(self) -> None:
        for value in ("1e999", "9" * 5000, "0" * 5000, "inf", "1_000", "\u0661"):
            with self.subTest(value=value[:10]):
                self.assertEqual(column([value])["type"], "string")


class TestMixedTypes(unittest.TestCase):
    def test_minority_values_are_drift_and_excluded_from_bounds(self) -> None:
        report = profile_csv("n,d\n1,2024-01-01\noops,2024-01-02\n3,2024-02-30\n")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 3, "index": 0, "name": "n", "expected": "int", "actual": "string", "value": "oops"},
                {"line": 4, "index": 1, "name": "d", "expected": "iso_date", "actual": "string", "value": "2024-02-30"},
            ],
        )
        self.assertEqual((report["columns"][0]["min"], report["columns"][0]["max"]), (1, 3))

    def test_without_a_majority_the_column_is_string(self) -> None:
        report = profile_csv("v,w\n1,a\nx,a\n")
        profile = report["columns"][0]
        self.assertEqual((profile["type"], profile["min"], profile["max"]), ("string", "1", "x"))
        self.assertEqual(profile["type_counts"], {"int": 1, "float": 0, "bool": 0, "iso_date": 0, "string": 1})
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_drift_line_after_blank_and_multiline_records(self) -> None:
        for end in ("\n", "\r\n", "\r"):
            with self.subTest(end=end):
                text = end.join(["", "n,note", '1,"two', 'lines"', "", "2,x", 'bad,"a', 'b"', "3,y", ""])
                report = profile_csv(text)
                self.assertEqual(report["header_line"], 2)
                self.assertEqual(report["row_count"], 4)
                self.assertEqual([d["line"] for d in report["anomalies"]["type_drift"]], [7])
                self.assertEqual(report["dialect"]["line_terminator"], end)


class TestStructure(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8\n9,10,11,12\n")
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}, {"line": 5, "expected": 3, "actual": 4}],
        )
        self.assertEqual([c["null_count"] for c in report["columns"]], [0, 0, 1])

    def test_whitespace_only_lines_are_blank(self) -> None:
        report = profile_csv("  \na,b\n1,2\n \t \n3\n")
        self.assertEqual((report["header_line"], report["row_count"]), (2, 2))
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 5, "expected": 2, "actual": 1}])

    def test_quoted_empty_and_delimiter_only_rows_are_records(self) -> None:
        self.assertEqual(profile_csv('v\n1\n""\n')["columns"][0]["null_count"], 1)
        self.assertEqual(profile_csv("a\tb\n1\t2\n\t\n")["row_count"], 2)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name, id ,ID\n1,a,x,2\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"], [{"line": 2, "name": "id", "indexes": [0, 2]}]
        )
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "string", "string", "int"])

    def test_high_null_threshold_is_inclusive(self) -> None:
        text = "a,b\n1,\n2,x\n"
        self.assertEqual(
            profile_csv(text)["anomalies"]["high_null_columns"],
            [{"line": 1, "index": 1, "name": "b", "null_rate": 0.5, "null_lines": [2]}],
        )
        self.assertEqual(profile_csv(text, high_null_threshold=0.51)["anomalies"]["high_null_columns"], [])


class TestDialect(unittest.TestCase):
    def test_delimiters(self) -> None:
        for delimiter in (",", ";", "\t", "|"):
            with self.subTest(delimiter=delimiter):
                report = profile_csv(f"a{delimiter}b\n1{delimiter}2\n")
                self.assertEqual(report["dialect"]["delimiter"], delimiter)
                self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_decimal_commas_do_not_hide_semicolons(self) -> None:
        self.assertEqual(profile_csv("a;b\n1,5;2,5\n")["dialect"]["delimiter"], ";")

    def test_quote_characters(self) -> None:
        single = profile_csv("a,b\n'x,y',1\n'it''s',2\n")
        self.assertEqual(single["dialect"]["quotechar"], "'")
        self.assertEqual(single["columns"][0]["max"], "x,y")
        self.assertEqual(single["anomalies"], NO_ANOMALIES)
        apostrophe = profile_csv("a,b\n'tis,1\ndon't,2\n")
        self.assertEqual(apostrophe["dialect"]["quotechar"], '"')
        self.assertEqual(apostrophe["row_count"], 2)

    def test_explicit_delimiter_and_byte_order_mark(self) -> None:
        report = profile_csv("\ufeffa:b\n1:2\n", delimiter=":")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])


class TestReport(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\ufeff", "\n\n", "  \n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertIsNone(report["header_line"])
                self.assertEqual((report["row_count"], report["columns"]), (0, []))
                self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_header_only(self) -> None:
        report = profile_csv("a,b")
        self.assertEqual([(c["type"], c["null_rate"], c["min"]) for c in report["columns"]], [("string", 0.0, None)] * 2)
        self.assertEqual(report["anomalies"], NO_ANOMALIES)
        self.assertIsNone(report["dialect"]["line_terminator"])

    def test_report_is_deterministic_json_in_column_order(self) -> None:
        text = "z,a,m\n1,x,\nbad,true,2024-01-01\n2,1.5\n"
        report = profile_csv(text)
        self.assertEqual([(c["index"], c["name"]) for c in report["columns"]], [(0, "z"), (1, "a"), (2, "m")])
        self.assertEqual(json.loads(render_json(report)), report)
        self.assertEqual(render_json(report), render_json(profile_csv(text)))

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n")
        for options in ({"delimiter": ""}, {"delimiter": "::"}, {"delimiter": '"'}, {"high_null_threshold": 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                profile_csv("a,b\n", **options)

    def test_unparseable_text_is_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot parse CSV"):
            profile_csv("a,b\n" + "x" * 200_000 + ",1\n")


if __name__ == "__main__":
    unittest.main()
