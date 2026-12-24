import csv
import json
import unittest

from repo_ready.csv_profiler_d24e1_033 import profile_csv

NO_ANOMALIES = {
    "ragged_rows": [],
    "duplicate_headers": [],
    "high_null_columns": [],
    "type_drift": [],
}


def column(*cells: str, name: str = "c") -> dict:
    """Profile one column; a constant second column keeps blank cells visible."""
    lines = [f"{name},k", *(f"{cell},x" for cell in cells)]
    return profile_csv("\n".join(lines) + "\n")["columns"][0]


def summary(profile: dict) -> tuple:
    return profile["type"], profile["distinct_count"], profile["min"], profile["max"]


class TestColumnTypes(unittest.TestCase):
    def test_full_report_for_mixed_type_columns(self) -> None:
        text = (
            "id,price,active,day,name\n"
            "10,1.5,true,2024-02-29,bob\n"
            "9,2,FALSE,2023-12-31,alice\n"
            "-3,,true,2024-01-01,bob\n"
        )

        report = profile_csv(text)

        self.assertEqual(
            report["dialect"], {"delimiter": ",", "quotechar": '"', "lineterminator": "\n"}
        )
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], NO_ANOMALIES)
        self.assertIs(report["ok"], True)
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4, 5])
        self.assertEqual(
            [c["name"] for c in report["columns"]], ["id", "price", "active", "day", "name"]
        )
        self.assertEqual(
            [summary(c) for c in report["columns"]],
            [
                ("int", 3, -3, 10),
                ("float", 2, 1.5, 2.0),
                ("bool", 2, False, True),
                ("iso_date", 3, "2023-12-31", "2024-02-29"),
                ("string", 2, "alice", "bob"),
            ],
        )
        self.assertEqual(
            report["columns"][1],
            {
                "position": 2,
                "name": "price",
                "type": "float",
                "type_counts": {"int": 1, "float": 1, "bool": 0, "iso_date": 0, "string": 0},
                "null_count": 1,
                "null_rate": 1 / 3,
                "distinct_count": 2,
                "min": 1.5,
                "max": 2.0,
            },
        )

    def test_float_forms_and_value_based_distinct(self) -> None:
        profile = column("1", "1.0", "+1e0", "-.5", "2.")

        self.assertEqual(summary(profile), ("float", 3, -0.5, 2.0))
        self.assertIsInstance(profile["max"], float)

    def test_numeric_looking_strings(self) -> None:
        for cell in ("007", "1_000", "1e999", "inf", "\u0661", "9" * 309, "1-2"):
            with self.subTest(cell=cell):
                self.assertEqual(column(cell)["type"], "string")

    def test_large_int_in_float_column(self) -> None:
        self.assertEqual(column("9" * 308, "0.5")["max"], float("9" * 308))

    def test_large_ints_stay_exact(self) -> None:
        self.assertEqual(
            summary(column("9007199254740993", "9007199254740992")),
            ("int", 2, 9007199254740992, 9007199254740993),
        )

    def test_iso_dates_must_be_valid_calendar_dates(self) -> None:
        self.assertEqual(summary(column("2024-02-29")), ("iso_date", 1, "2024-02-29", "2024-02-29"))
        for cell in ("2023-02-29", "2024-13-01", "20240101", "2024-1-1", "2024-01-01T00:00:00"):
            with self.subTest(cell=cell):
                self.assertNotEqual(column(cell)["type"], "iso_date")

    def test_no_majority_is_string_without_drift(self) -> None:
        report = profile_csv("c,k\n1,x\ntrue,x\n2024-01-01,x\nabc,x\n")

        self.assertEqual(summary(report["columns"][0]), ("string", 4, "1", "true"))
        self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_exact_half_is_not_a_majority(self) -> None:
        self.assertEqual(column("1", "abc")["type"], "string")

    def test_null_tokens(self) -> None:
        profile = column("", "  ", "NULL", "None", "NA", "n/a", "NaN", "5")

        self.assertEqual(profile["null_count"], 7)
        self.assertEqual(profile["null_rate"], 0.875)
        self.assertEqual(summary(profile), ("int", 1, 5, 5))

    def test_all_null_column(self) -> None:
        profile = column("", "")

        self.assertEqual(profile["null_rate"], 1.0)
        self.assertEqual(summary(profile), ("string", 0, None, None))


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")

        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected_fields": 3, "actual_fields": 2},
                {"line": 4, "expected_fields": 3, "actual_fields": 4},
            ],
        )
        self.assertIs(report["ok"], False)
        self.assertEqual(len(report["columns"]), 3)
        self.assertEqual(report["columns"][2]["null_count"], 1)
        self.assertEqual(summary(report["columns"][2]), ("int", 2, 3, 8))

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nb,a, b,A,a,b\n1,2,3,4,5,6\n")

        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 2, "name": "b", "positions": [1, 3, 6]},
                {"line": 2, "name": "a", "positions": [2, 5]},
            ],
        )
        self.assertEqual([c["min"] for c in report["columns"]], [1, 2, 3, 4, 5, 6])

    def test_high_null_columns(self) -> None:
        text = "a,b,c\n1,,x\n2,NA,\n3,5,y\n4,6,z\n"

        report = profile_csv(text)

        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"position": 2, "name": "b", "null_rate": 0.5, "lines": [2, 3]}],
        )
        strict = profile_csv(text, high_null_threshold=0.51)
        self.assertEqual(strict["anomalies"]["high_null_columns"], [])
        loose = profile_csv(text, high_null_threshold=0.25)
        self.assertEqual(
            [entry["name"] for entry in loose["anomalies"]["high_null_columns"]], ["b", "c"]
        )

    def test_type_drift(self) -> None:
        report = profile_csv(
            "n,day\n1,2024-01-01\n2,oops\nabc,2024-01-02\n3,2024-01-03\ntrue,2024-01-04\n4,7\n"
        )

        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": line,
                    "position": position,
                    "name": name,
                    "expected_type": expected,
                    "actual_type": actual,
                    "value": value,
                }
                for line, position, name, expected, actual, value in [
                    (4, 1, "n", "int", "string", "abc"),
                    (6, 1, "n", "int", "bool", "true"),
                    (3, 2, "day", "iso_date", "string", "oops"),
                    (7, 2, "day", "iso_date", "int", "7"),
                ]
            ],
        )
        self.assertEqual(summary(report["columns"][0]), ("int", 6, 1, 4))

    def test_float_in_int_column_widens_instead_of_drifting(self) -> None:
        report = profile_csv("n,k\n1,x\n2,x\n2.5,x\n")

        self.assertEqual(report["columns"][0]["type"], "float")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_line_numbers_with_blank_lines_and_quoted_newlines(self) -> None:
        for newline in ("\n", "\r\n", "\r"):
            with self.subTest(newline=newline):
                lines = ["", '"n', '",note', '1,"two', 'lines"', "", "2,x", 'bad,"y', '"', "3", "4,z"]

                report = profile_csv(newline.join(lines))

                self.assertEqual(report["header_line"], 2)
                self.assertEqual(report["row_count"], 5)
                self.assertEqual(report["dialect"]["lineterminator"], newline)
                self.assertEqual([e["line"] for e in report["anomalies"]["type_drift"]], [8])
                self.assertEqual([e["line"] for e in report["anomalies"]["ragged_rows"]], [10])


class TestDialect(unittest.TestCase):
    def test_delimiters(self) -> None:
        for delimiter in (",", ";", "\t", "|"):
            with self.subTest(delimiter=delimiter):
                report = profile_csv(f"a{delimiter}b\n1{delimiter}2\n")

                self.assertEqual(report["dialect"]["delimiter"], delimiter)
                self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])

    def test_consistent_delimiter_wins(self) -> None:
        report = profile_csv("price, usd;qty\n5;3\n6;4\n")

        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["name"] for c in report["columns"]], ["price, usd", "qty"])

    def test_quoted_delimiters(self) -> None:
        report = profile_csv('a,b\n"x;y,z",1\n')

        self.assertEqual(report["columns"][0]["min"], "x;y,z")
        self.assertIs(report["ok"], True)

    def test_single_quotes(self) -> None:
        report = profile_csv("a,b\n'x,y',1\n")

        self.assertEqual(report["dialect"]["quotechar"], "'")
        self.assertEqual(report["columns"][0]["min"], "x,y")
        self.assertIs(report["ok"], True)

    def test_apostrophes_are_not_quotes(self) -> None:
        report = profile_csv("a,b\nit's,1\ndon't,2\n")

        self.assertEqual(report["dialect"]["quotechar"], '"')
        self.assertEqual(report["columns"][0]["min"], "don't")

    def test_single_column_and_byte_order_mark(self) -> None:
        report = profile_csv("\ufeffid\n1\n2\n")

        self.assertEqual(report["dialect"]["delimiter"], ",")
        self.assertEqual(report["columns"][0]["name"], "id")
        self.assertEqual(summary(report["columns"][0]), ("int", 2, 1, 2))


class TestReport(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text, newline in (("", None), ("\ufeff", None), ("\n\n", "\n")):
            with self.subTest(text=text):
                self.assertEqual(
                    profile_csv(text),
                    {
                        "dialect": {"delimiter": ",", "quotechar": '"', "lineterminator": newline},
                        "header_line": None,
                        "row_count": 0,
                        "columns": [],
                        "anomalies": NO_ANOMALIES,
                        "ok": True,
                    },
                )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")

        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(summary(report["columns"][0]), ("string", 0, None, None))
        self.assertIs(report["ok"], True)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,z\n1,2024-01-01,true\n2.5,2024-01-02,\nx,bad,false\n4,2024-01-03\n"

        first = profile_csv(text)

        self.assertEqual(json.dumps(first), json.dumps(profile_csv(text)))
        self.assertEqual(json.loads(json.dumps(first, allow_nan=False)), first)
        self.assertEqual([c["name"] for c in first["columns"]], ["z", "a", "z"])

    def test_oversized_field_raises_csv_error(self) -> None:
        with self.assertRaises(csv.Error):
            profile_csv("a,b\n" + "x" * (csv.field_size_limit() + 1) + ",1\n")

    def test_long_line_only_oversized_for_wrong_delimiters(self) -> None:
        cell = "x" * (csv.field_size_limit() // 2 + 1)

        report = profile_csv(f"a;b\n{cell};{cell}\n")

        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertIs(report["ok"], True)

    def test_invalid_arguments(self) -> None:
        for text in (None, b"a,b\n"):
            with self.assertRaises(TypeError):
                profile_csv(text)
        for threshold in (True, "0.5", None):
            with self.assertRaises(TypeError):
                profile_csv("a\n", high_null_threshold=threshold)
        for threshold in (0, -1, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                profile_csv("a\n", high_null_threshold=threshold)


if __name__ == "__main__":
    unittest.main()
