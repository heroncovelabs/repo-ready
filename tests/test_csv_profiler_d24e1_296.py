import json
import unittest

from repo_ready.csv_profiler_d24e1_296 import profile_csv

NO_ANOMALIES = {
    "ragged_rows": [],
    "duplicate_headers": [],
    "high_null_columns": [],
    "type_drift": [],
}


def single_column(*values: str) -> dict:
    """Profile one column ``v`` holding ``values`` on lines 2, 3, ..."""
    return profile_csv("\n".join(["v", *values]) + "\n")


class TestColumns(unittest.TestCase):
    def test_every_type_with_bounds(self) -> None:
        report = profile_csv(
            "id,price,active,joined,note\n"
            "1,1.5,true,2024-01-31,hello\n"
            "10,2,FALSE,2023-12-01,world\n"
            "-3,,true,2024-02-29,hello\n"
        )

        summary = [
            (c["position"], c["name"], c["type"], c["null_count"], c["distinct_count"], c["min"], c["max"])
            for c in report["columns"]
        ]
        self.assertEqual(
            summary,
            [
                (1, "id", "int", 0, 3, -3, 10),
                (2, "price", "float", 1, 2, 1.5, 2.0),
                (3, "active", "bool", 0, 2, False, True),
                (4, "joined", "iso_date", 0, 3, "2023-12-01", "2024-02-29"),
                (5, "note", "string", 0, 2, "hello", "world"),
            ],
        )
        self.assertEqual(report["columns"][1]["null_rate"], 0.333333)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual(report["anomalies"], NO_ANOMALIES)
        self.assertIs(report["ok"], True)

    def test_mixed_types_without_majority_are_string(self) -> None:
        report = single_column("1", "true", "2024-01-01", "x")
        column = report["columns"][0]

        self.assertEqual(column["type"], "string")
        self.assertEqual(
            column["type_counts"], {"int": 1, "float": 0, "bool": 1, "iso_date": 1, "string": 1}
        )
        self.assertEqual((column["min"], column["max"]), ("1", "x"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_exact_half_is_not_a_majority(self) -> None:
        self.assertEqual(single_column("1", "x")["columns"][0]["type"], "string")

    def test_value_classification(self) -> None:
        cases = {
            "+5": "int",
            "0": "int",
            "007": "string",
            "1_000": "string",
            "9" * 5000: "string",
            "1e3": "float",
            ".5": "float",
            "1.": "float",
            "1e999": "string",
            "inf": "string",
            "True": "bool",
            "yes": "string",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "20240229": "int",
            "2024-W01-1": "string",
            "2024-01-01T00:00:00": "string",
        }
        for value, expected in cases.items():
            with self.subTest(value=value[:20]):
                report = single_column(value)
                self.assertEqual(report["columns"][0]["type"], expected)
                json.dumps(report, allow_nan=False)

    def test_null_tokens(self) -> None:
        column = single_column("1", "NULL", "None", "NA", "n/a", "NaN", '""')["columns"][0]

        self.assertEqual((column["type"], column["null_count"]), ("int", 6))
        self.assertEqual(column["null_rate"], 0.857143)
        self.assertEqual(column["distinct_count"], 1)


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
        self.assertEqual([c["null_count"] for c in report["columns"]], [0, 0, 1])
        self.assertIs(report["ok"], False)

    def test_line_numbers_account_for_blank_and_multiline_records(self) -> None:
        for newline in ("\n", "\r\n", "\r"):
            with self.subTest(newline=newline):
                text = '\na,b\n\n1,"x\ny"\n2\n\n3,"p\nq",r\n'.replace("\n", newline)
                report = profile_csv(text)

                self.assertEqual(report["header_line"], 2)
                self.assertEqual(report["row_count"], 3)
                self.assertEqual(
                    [row["line"] for row in report["anomalies"]["ragged_rows"]], [6, 8]
                )

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name, id,x,name,id\n1,a,2,b,c,3\n")

        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 2, "name": "id", "positions": [1, 3, 6]},
                {"line": 2, "name": "name", "positions": [2, 5]},
            ],
        )
        self.assertEqual(
            [(c["position"], c["name"]) for c in report["columns"]],
            [(1, "id"), (2, "name"), (3, "id"), (4, "x"), (5, "name"), (6, "id")],
        )

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,x\n3,null\n4,y\n"

        self.assertEqual(
            profile_csv(text)["anomalies"]["high_null_columns"],
            [{"line": 1, "position": 2, "name": "b", "null_rate": 0.5, "null_lines": [2, 4]}],
        )
        self.assertEqual(
            profile_csv(text, null_threshold=0.51)["anomalies"]["high_null_columns"], []
        )

    def test_all_null_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        column = report["columns"][1]

        self.assertEqual((column["type"], column["null_rate"]), ("string", 1.0))
        self.assertEqual((column["distinct_count"], column["min"], column["max"]), (0, None, None))

    def test_type_drift_is_sorted_by_line_then_position(self) -> None:
        report = profile_csv(
            "n,d\n1,2024-01-01\n2,2024-13-01\noops,2024-01-03\n4,2024-01-04\ntrue,7\n6,2024-01-06\n"
        )

        self.assertEqual(
            [
                (d["line"], d["position"], d["name"], d["expected"], d["actual"], d["value"])
                for d in report["anomalies"]["type_drift"]
            ],
            [
                (3, 2, "d", "iso_date", "string", "2024-13-01"),
                (4, 1, "n", "int", "string", "oops"),
                (6, 1, "n", "int", "bool", "true"),
                (6, 2, "d", "iso_date", "int", "7"),
            ],
        )
        self.assertEqual([(c["min"], c["max"]) for c in report["columns"]][0], (1, 6))

    def test_int_in_float_column_is_not_drift(self) -> None:
        report = single_column("1", "2", "2.5")

        self.assertEqual(report["columns"][0]["type"], "float")
        self.assertEqual(report["anomalies"]["type_drift"], [])


class TestDialect(unittest.TestCase):
    def test_delimiters(self) -> None:
        for delimiter in (",", ";", "\t", "|"):
            with self.subTest(delimiter=delimiter):
                report = profile_csv("a,b,c\r\n1,2,3\r\n4,5\r\n".replace(",", delimiter))
                self.assertEqual(
                    report["dialect"],
                    {"delimiter": delimiter, "quotechar": '"', "line_terminator": "\r\n"},
                )
                self.assertEqual(report["column_count"], 3)

    def test_decimal_commas_do_not_hide_semicolons(self) -> None:
        self.assertEqual(profile_csv("a;b\n1,5;2,5\n")["dialect"]["delimiter"], ";")

    def test_quoted_delimiters(self) -> None:
        for quote in ('"', "'"):
            with self.subTest(quote=quote):
                report = profile_csv(f"a,b\n1, {quote}x, y{quote}\n")
                self.assertEqual(report["dialect"]["quotechar"], quote)
                self.assertEqual(report["columns"][1]["min"], "x, y")
                self.assertIs(report["ok"], True)

    def test_apostrophes_are_not_quotes(self) -> None:
        report = profile_csv("a,b\nit's,'tis\n")

        self.assertEqual(report["dialect"]["quotechar"], '"')
        self.assertEqual(report["columns"][1]["min"], "'tis")

    def test_byte_order_mark_is_dropped(self) -> None:
        self.assertEqual(profile_csv("\ufeffid,b\n1,2\n")["columns"][0]["name"], "id")


class TestReport(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text, terminator in (("", None), ("\ufeff", None), ("\n\n", "\n")):
            with self.subTest(text=text):
                self.assertEqual(
                    profile_csv(text),
                    {
                        "dialect": {
                            "delimiter": ",",
                            "quotechar": '"',
                            "line_terminator": terminator,
                        },
                        "header_line": None,
                        "row_count": 0,
                        "column_count": 0,
                        "columns": [],
                        "anomalies": NO_ANOMALIES,
                        "ok": True,
                    },
                )

    def test_header_only(self) -> None:
        report = profile_csv("a,b")

        self.assertEqual((report["header_line"], report["row_count"]), (1, 0))
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertIs(report["ok"], True)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,z\n1,,2024-01-01\nx,true\n3,1.5,2024-01-03,extra\n"
        first = profile_csv(text)

        self.assertEqual(json.dumps(first), json.dumps(profile_csv(text)))
        self.assertEqual(json.loads(json.dumps(first, allow_nan=False)), first)
        self.assertEqual([c["position"] for c in first["columns"]], [1, 2, 3])

    def test_invalid_arguments(self) -> None:
        for text in (None, b"a,b\n"):
            with self.assertRaises(TypeError):
                profile_csv(text)
        for value in (True, "0.5", None):
            with self.assertRaises(TypeError):
                profile_csv("a\n", null_threshold=value)
        for value in (0, -0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                profile_csv("a\n", null_threshold=value)


if __name__ == "__main__":
    unittest.main()
