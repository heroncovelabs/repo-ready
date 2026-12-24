import json
import unittest

from repo_ready.csv_profiler_m23_a09 import profile_csv


def column(values: list[str]) -> dict:
    """Profile ``values`` as the second column of an otherwise clean table."""
    rows = "".join(f"r{index},{value}\n" for index, value in enumerate(values))
    return profile_csv("key,value\n" + rows)["columns"][1]


def bounds(profile: dict) -> tuple:
    return profile["type"], profile["min"], profile["max"]


class TestColumns(unittest.TestCase):
    def test_full_report(self) -> None:
        report = profile_csv("id,name\n2,bob\n10,\n2,alice\n")

        self.assertEqual(
            report,
            {
                "dialect": {"delimiter": ",", "quotechar": '"', "line_terminator": "\n"},
                "header_line": 1,
                "row_count": 3,
                "columns": [
                    {
                        "position": 1,
                        "name": "id",
                        "type": "int",
                        "type_counts": {
                            "int": 3, "float": 0, "bool": 0, "iso_date": 0, "string": 0,
                        },
                        "null_count": 0,
                        "null_rate": 0.0,
                        "distinct_count": 2,
                        "min": 2,
                        "max": 10,
                    },
                    {
                        "position": 2,
                        "name": "name",
                        "type": "string",
                        "type_counts": {
                            "int": 0, "float": 0, "bool": 0, "iso_date": 0, "string": 2,
                        },
                        "null_count": 1,
                        "null_rate": 0.333333,
                        "distinct_count": 2,
                        "min": "alice",
                        "max": "bob",
                    },
                ],
                "anomalies": {
                    "ragged_rows": [],
                    "duplicate_headers": [],
                    "high_null_columns": [],
                    "type_drift": [],
                },
                "ok": True,
            },
        )

    def test_int(self) -> None:
        self.assertEqual(bounds(column(["9", "-3", "+10", "0"])), ("int", -3, 10))

    def test_ints_widen_to_float(self) -> None:
        self.assertEqual(bounds(column(["1", "2", ".5", "-1.5e1"])), ("float", -15.0, 2.0))

    def test_bool(self) -> None:
        self.assertEqual(bounds(column(["true", "FALSE", "True"])), ("bool", False, True))

    def test_iso_dates(self) -> None:
        profile = column(["2024-02-29", "2023-12-31", "2024-01-01"])

        self.assertEqual(bounds(profile), ("iso_date", "2023-12-31", "2024-02-29"))

    def test_invalid_iso_dates_are_strings(self) -> None:
        for value in ("2023-02-29", "2024-13-01", "2024-1-1", "20240101x", "0000-01-01"):
            with self.subTest(value=value):
                self.assertEqual(column([value])["type"], "string")

    def test_values_that_only_look_numeric_are_strings(self) -> None:
        for value in ("007", "1_000", "inf", "1e999", "\u0661", "1.2.3", ".", "9" * 5000):
            with self.subTest(value=value[:10]):
                self.assertEqual(column([value])["type"], "string")

    def test_no_majority_is_string(self) -> None:
        profile = column(["1", "true", "2024-01-01", "x"])

        self.assertEqual(bounds(profile), ("string", "1", "x"))
        self.assertEqual(
            profile["type_counts"],
            {"int": 1, "float": 0, "bool": 1, "iso_date": 1, "string": 1},
        )

    def test_null_tokens(self) -> None:
        profile = column(["", "NULL", "none", "NA", "n/a", "NaN", "  ", "5"])

        self.assertEqual(profile["null_count"], 7)
        self.assertEqual(profile["null_rate"], 0.875)
        self.assertEqual(profile["distinct_count"], 1)
        self.assertEqual(bounds(profile), ("int", 5, 5))

    def test_all_null_column(self) -> None:
        profile = column(["", ""])

        self.assertEqual(bounds(profile), ("string", None, None))
        self.assertEqual((profile["null_rate"], profile["distinct_count"]), (1.0, 0))


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n")

        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["columns"][2]["null_count"], 1)
        self.assertEqual(len(report["columns"]), 3)
        self.assertIs(report["ok"], False)

    def test_line_numbers_after_multiline_fields(self) -> None:
        for newline in ("\n", "\r\n", "\r"):
            with self.subTest(newline=newline):
                text = 'a,b\n1,"x\n\ny"\n2\n"p\nq"\n'.replace("\n", newline)
                ragged = profile_csv(text)["anomalies"]["ragged_rows"]
                self.assertEqual([item["line"] for item in ragged], [5, 6])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,x, id ,X,x,id\n1,2,3,4,5,6\n")

        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 2, "name": "id", "columns": [1, 3, 6]},
                {"line": 2, "name": "x", "columns": [2, 5]},
            ],
        )
        self.assertEqual([item["min"] for item in report["columns"]], [1, 2, 3, 4, 5, 6])

    def test_high_null_columns(self) -> None:
        text = "a,b,c\n1,,\n2,x,\n3,,z\n4,y,z\n5,w,z\n"

        def flagged(**kwargs: float) -> list[dict]:
            return profile_csv(text, **kwargs)["anomalies"]["high_null_columns"]

        self.assertEqual(flagged(), [])
        self.assertEqual(
            flagged(null_threshold=0.4),
            [
                {"column": 2, "name": "b", "null_rate": 0.4, "lines": [2, 4]},
                {"column": 3, "name": "c", "null_rate": 0.4, "lines": [2, 3]},
            ],
        )

    def test_default_null_threshold_is_inclusive_half(self) -> None:
        report = profile_csv("a,b\n1,\n2,x\n")

        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": 2, "name": "b", "null_rate": 0.5, "lines": [2]}],
        )
        self.assertIs(report["ok"], False)

    def test_type_drift(self) -> None:
        report = profile_csv(
            "n,day\n1,2024-01-01\n2,soon\noops,2024-01-02\n2024-01-01,3\n3,2024-01-03\n4,2024-01-04\n"
        )

        self.assertEqual(
            [
                (item["line"], item["column"], item["name"], item["expected"], item["actual"], item["value"])
                for item in report["anomalies"]["type_drift"]
            ],
            [
                (3, 2, "day", "iso_date", "string", "soon"),
                (4, 1, "n", "int", "string", "oops"),
                (5, 1, "n", "int", "iso_date", "2024-01-01"),
                (5, 2, "day", "iso_date", "int", "3"),
            ],
        )
        self.assertEqual(bounds(report["columns"][0]), ("int", 1, 4))

    def test_string_columns_do_not_drift(self) -> None:
        report = profile_csv("k,v\na,1\nb,x\nc,y\n")

        self.assertEqual(report["columns"][1]["type"], "string")
        self.assertIs(report["ok"], True)


class TestEmptyInput(unittest.TestCase):
    def test_no_records(self) -> None:
        for text in ("", "\ufeff", "\n\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertIsNone(report["header_line"])
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["dialect"]["delimiter"], ",")
                self.assertIs(report["ok"], True)

    def test_header_only(self) -> None:
        report = profile_csv("a,b")

        self.assertEqual([item["name"] for item in report["columns"]], ["a", "b"])
        self.assertEqual([item["null_rate"] for item in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["row_count"], 0)
        self.assertIs(report["ok"], True)


class TestDialect(unittest.TestCase):
    def test_delimiters(self) -> None:
        for delimiter in (",", ";", "\t", "|"):
            with self.subTest(delimiter=delimiter):
                report = profile_csv(f"a{delimiter}b\n1{delimiter}2\n")
                self.assertEqual(report["dialect"]["delimiter"], delimiter)
                self.assertEqual(len(report["columns"]), 2)

    def test_decimal_commas_do_not_hide_semicolons(self) -> None:
        self.assertEqual(profile_csv("a;b\n1,5;2,5\n")["dialect"]["delimiter"], ";")

    def test_explicit_delimiter_overrides_detection(self) -> None:
        report = profile_csv("last, first\ndoe, jo\n", delimiter="|")

        self.assertEqual(report["dialect"]["delimiter"], "|")
        self.assertEqual([item["name"] for item in report["columns"]], ["last, first"])
        self.assertEqual(report["columns"][0]["min"], "doe, jo")

    def test_quoted_delimiters(self) -> None:
        for quote in ('"', "'"):
            with self.subTest(quote=quote):
                report = profile_csv(f"a,b\n1, {quote}x,y{quote}\n")
                self.assertEqual(report["dialect"]["quotechar"], quote)
                self.assertEqual(report["columns"][1]["min"], "x,y")
                self.assertIs(report["ok"], True)

    def test_apostrophes_are_not_quotes(self) -> None:
        report = profile_csv("a,b\n'tis,it's\n")

        self.assertEqual(report["dialect"]["quotechar"], '"')
        self.assertEqual(report["columns"][0]["min"], "'tis")

    def test_line_terminator(self) -> None:
        for ending in ("\n", "\r\n", "\r"):
            with self.subTest(ending=ending):
                report = profile_csv(f"a,b{ending}1,2{ending}")
                self.assertEqual(report["dialect"]["line_terminator"], ending)
        self.assertIsNone(profile_csv("a,b")["dialect"]["line_terminator"])

    def test_byte_order_mark_is_ignored(self) -> None:
        self.assertEqual(profile_csv("\ufeffa,b\n")["columns"][0]["name"], "a")


class TestReport(unittest.TestCase):
    def test_json_is_deterministic_and_in_column_order(self) -> None:
        text = "z,a,m,a\n1,true,2024-01-01,\n1.5,x,,\nq,false,2024-01-02,1,2\n"

        first = json.dumps(profile_csv(text), allow_nan=False)
        second = json.dumps(profile_csv(text), allow_nan=False)

        self.assertEqual(first, second)
        report = json.loads(first)
        self.assertEqual(report, profile_csv(text))
        self.assertEqual([item["position"] for item in report["columns"]], [1, 2, 3, 4])
        self.assertEqual([item["name"] for item in report["columns"]], ["z", "a", "m", "a"])

    def test_invalid_arguments(self) -> None:
        for kwargs in ({"delimiter": 1}, {"null_threshold": True}, {"null_threshold": "1"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                profile_csv("a", **kwargs)
        for kwargs in (
            {"delimiter": ""},
            {"delimiter": ",,"},
            {"delimiter": "\n"},
            {"null_threshold": 0},
            {"null_threshold": 1.5},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                profile_csv("a", **kwargs)
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n")

    def test_unparsable_text_raises_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot parse CSV"):
            profile_csv("a,b\n1," + "x" * 200_000)


if __name__ == "__main__":
    unittest.main()
