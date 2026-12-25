import json
import unittest

from repo_ready.csv_profiler_d24e1_309 import TYPES, profile_csv

NO_ANOMALIES = {"ragged_rows": [], "duplicate_headers": [], "high_null_columns": [], "type_drift": []}


def column(values: list[str], **options: float) -> dict:
    """Profile ``values`` as the second column of a two-column CSV."""
    text = "id,v\n" + "".join(f"{number},{value}\n" for number, value in enumerate(values))
    return profile_csv(text, **options)["columns"][1]


class TestTypes(unittest.TestCase):
    def test_mixed_types_across_columns(self) -> None:
        text = (
            "id,price,active,created,name\n"
            "10,1.5,true,2024-02-29,bob\n"
            "9,2,FALSE,2023-12-31,alice\n"
            "-3,-1e1,True,2024-01-01,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual([c["type"] for c in report["columns"]], list(TYPES))
        self.assertEqual(
            [(c["min"], c["max"]) for c in report["columns"]],
            [(-3, 10), (-10.0, 2.0), (False, True), ("2023-12-31", "2024-02-29"), ("alice", "bob")],
        )
        self.assertEqual([c["distinct_count"] for c in report["columns"]], [3, 3, 2, 3, 2])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_distinct_count_compares_typed_values(self) -> None:
        self.assertEqual(column(["1", "+1", "01", "2"])["distinct_count"], 2)
        self.assertEqual(column(["1", "1.0", "1e0"])["distinct_count"], 1)
        self.assertEqual(column(["a", "A", "a"])["distinct_count"], 2)
        self.assertEqual(column(["1", "1", "1", "1", "x", "x", "y"])["distinct_count"], 3)

    def test_int_and_float_widen_to_float(self) -> None:
        result = column(["1", "2", "2.5"])
        self.assertEqual((result["type"], result["min"], result["max"]), ("float", 1.0, 2.5))
        self.assertIsInstance(result["min"], float)

    def test_no_majority_is_string_without_drift(self) -> None:
        report = profile_csv("id,v\n1,5\n2,true\n3,x\n4,2024-01-01\n")
        result = report["columns"][1]
        self.assertEqual((result["type"], result["min"], result["max"]), ("string", "2024-01-01", "x"))
        self.assertEqual(result["type_counts"], {"int": 1, "float": 0, "bool": 1, "iso_date": 1, "string": 1})
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_invalid_or_non_date_text_is_not_iso_date(self) -> None:
        for value in ("2023-02-29", "2024-13-01", "20240101", "2024-1-1", "2024-01-01T00:00:00"):
            with self.subTest(value=value):
                self.assertNotEqual(column([value])["type"], "iso_date")

    def test_non_finite_numbers_are_strings(self) -> None:
        for value in ("inf", "1e999", "9" * 5000):
            with self.subTest(value=value[:10]):
                self.assertEqual(column([value])["type"], "string")


class TestNulls(unittest.TestCase):
    def test_null_rate_and_tokens(self) -> None:
        result = column(["", "NULL", "n/a", "7", " 7 ", "8", "9", "7"])
        self.assertEqual((result["null_count"], result["null_rate"]), (3, 0.375))
        self.assertEqual((result["type"], result["distinct_count"]), ("int", 3))

    def test_high_null_threshold_is_inclusive(self) -> None:
        text = "a,b,c\n1,,\n2,x,\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"index": 1, "name": "b", "null_rate": 0.5}, {"index": 2, "name": "c", "null_rate": 1.0}],
        )
        self.assertEqual((report["columns"][2]["min"], report["columns"][2]["max"]), (None, None))
        strict = profile_csv(text, high_null_threshold=0.75)
        self.assertEqual([c["name"] for c in strict["anomalies"]["high_null_columns"]], ["c"])

    def test_invalid_arguments(self) -> None:
        for threshold in (0, 1.5, float("nan")):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                profile_csv("a\n", high_null_threshold=threshold)
        with self.assertRaises(TypeError):
            profile_csv("a\n", high_null_threshold=True)
        with self.assertRaises(TypeError):
            profile_csv(b"a\n")


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}, {"line": 4, "expected": 3, "actual": 4}],
        )
        self.assertEqual([c["null_count"] for c in report["columns"]], [0, 0, 1])

    def test_line_numbers_with_blank_lines_and_multiline_fields(self) -> None:
        for newline in ("\n", "\r\n", "\r"):
            with self.subTest(newline=newline):
                lines = ["", "a,b", '1,"x', '', 'y"', "", "2", "oops,z", "3,w"]
                report = profile_csv(newline.join(lines))
                self.assertEqual(report["header_line"], 2)
                self.assertEqual(report["row_count"], 4)
                self.assertEqual([r["line"] for r in report["anomalies"]["ragged_rows"]], [7])
                self.assertEqual([d["line"] for d in report["anomalies"]["type_drift"]], [8])
                self.assertEqual(report["dialect"]["line_terminator"], newline)

    def test_record_starting_on_multiline_field_uses_first_line(self) -> None:
        report = profile_csv('a,b\n1,2\n"x\ny",3,4\n5,6\n7,8\n')
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 3, "expected": 2, "actual": 3}])
        self.assertEqual([d["line"] for d in report["anomalies"]["type_drift"]], [3])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,x,id, x ,ID,id\n1,2,3,4,5,6\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "line": 2, "columns": [0, 2, 5]}, {"name": "x", "line": 2, "columns": [1, 3]}],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4, 5])
        self.assertEqual([c["max"] for c in report["columns"]], [1, 2, 3, 4, 5, 6])

    def test_type_drift_in_column_then_line_order(self) -> None:
        report = profile_csv("n,d\n1,2024-01-01\n2,soon\nx,2024-01-03\n4,2024-01-04\n5.5,7\n6,2024-01-06\n")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 4, "index": 0, "name": "n", "expected": "float", "actual": "string", "value": "x"},
                {"line": 3, "index": 1, "name": "d", "expected": "iso_date", "actual": "string", "value": "soon"},
                {"line": 6, "index": 1, "name": "d", "expected": "iso_date", "actual": "int", "value": "7"},
            ],
        )
        self.assertEqual((report["columns"][1]["min"], report["columns"][1]["max"]), ("2024-01-01", "2024-01-06"))


class TestDialect(unittest.TestCase):
    def test_delimiters(self) -> None:
        for delimiter in (",", ";", "\t", "|"):
            with self.subTest(delimiter=delimiter):
                report = profile_csv(f"a{delimiter}b\n1{delimiter}2\n3\n")
                self.assertEqual(report["dialect"]["delimiter"], delimiter)
                self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_consistent_delimiter_wins(self) -> None:
        report = profile_csv("name, full;age\nbob;3\namy;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")

    def test_quoted_delimiters_and_bom(self) -> None:
        report = profile_csv('\ufeffa,b\n1, "x,y"\n')
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(report["columns"][1]["max"], "x,y")
        self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_unparseable_field_raises_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid CSV at line 2"):
            profile_csv("a,b\n1," + "x" * 200000 + "\n")


class TestReport(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text, terminator in (("", None), ("\ufeff", None), ("\n\n", "\n")):
            with self.subTest(text=text):
                self.assertEqual(
                    profile_csv(text),
                    {
                        "dialect": {"delimiter": ",", "quotechar": '"', "line_terminator": terminator},
                        "header_line": None,
                        "row_count": 0,
                        "columns": [],
                        "anomalies": NO_ANOMALIES,
                    },
                )

    def test_header_only(self) -> None:
        report = profile_csv("a,b")
        self.assertEqual((report["header_line"], report["row_count"]), (1, 0))
        self.assertEqual(
            report["columns"][0],
            {
                "index": 0,
                "name": "a",
                "type": "string",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 0,
                "min": None,
                "max": None,
                "type_counts": {"int": 0, "float": 0, "bool": 0, "iso_date": 0, "string": 0},
            },
        )
        self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_report_is_deterministic_json(self) -> None:
        text = "z,a,z\n1,2024-01-01,true\n2,nan,false\nx,2024-01-02\n3.5,,true\n"
        first = json.dumps(profile_csv(text), allow_nan=False)
        self.assertEqual(first, json.dumps(profile_csv(text), allow_nan=False))
        self.assertEqual(json.loads(first), profile_csv(text))
        self.assertEqual([c["name"] for c in json.loads(first)["columns"]], ["z", "a", "z"])


if __name__ == "__main__":
    unittest.main()
