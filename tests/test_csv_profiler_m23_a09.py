import json
import unittest

from repo_ready.csv_profiler_m23_a09 import profile_csv

NO_ANOMALIES = {
    "ragged_rows": [],
    "duplicate_headers": [],
    "high_null_columns": [],
    "type_drift": [],
}


def column(report: dict, index: int = 1) -> dict:
    return report["columns"][index - 1]


class TestSchema(unittest.TestCase):
    def test_types_and_bounds(self) -> None:
        report = profile_csv(
            "i,f,b,d,s\n10,1,TRUE,2024-02-29,pear\n-2,2.5,false,2023-12-31,apple\n10,1e1,true,2024-01-01,pear\n"
        )

        self.assertEqual(
            [(c["name"], c["type"], c["min"], c["max"], c["distinct_count"]) for c in report["columns"]],
            [
                ("i", "int", -2, 10, 2),
                ("f", "float", 1.0, 10.0, 3),
                ("b", "bool", False, True, 3),
                ("d", "iso_date", "2023-12-31", "2024-02-29", 3),
                ("s", "string", "apple", "pear", 2),
            ],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual(report["anomalies"], NO_ANOMALIES)
        self.assertIs(report["ok"], True)

    def test_values_that_stay_strings(self) -> None:
        for value in ("nan", "inf", "1e999", " 1", "1_000", "2023-02-29", "2024/01/01", "yes"):
            with self.subTest(value=value):
                self.assertEqual(column(profile_csv(f"a\n{value}\n", delimiter=","))["type"], "string")

    def test_null_rates(self) -> None:
        report = profile_csv("a,b\n1,\n2,x\n3,\n", high_null_threshold=1)

        self.assertEqual((column(report, 2)["null_count"], column(report, 2)["null_rate"]), (2, 0.666667))
        self.assertEqual(column(report, 1)["null_rate"], 0.0)
        self.assertIs(report["ok"], True)

    def test_report_is_deterministic_json(self) -> None:
        text = "z,a,m\n1,x,\n"
        report = profile_csv(text)

        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])
        self.assertEqual(json.dumps(report), json.dumps(profile_csv(text)))
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)


class TestDialect(unittest.TestCase):
    def test_detects_delimiters(self) -> None:
        for delimiter in (",", ";", "\t", "|"):
            with self.subTest(delimiter=delimiter):
                report = profile_csv(f"a{delimiter}b\n1{delimiter}2\n")
                self.assertEqual(report["dialect"], {"delimiter": delimiter, "quotechar": '"'})
                self.assertEqual(report["column_count"], 2)

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n", delimiter=",")

        self.assertEqual(report["column_count"], 1)


class TestAnomalies(unittest.TestCase):
    def test_mixed_types_report_drift_lines(self) -> None:
        report = profile_csv("n,d\n1,2024-01-01\n2,2024-02-30\nabc,2024-03-01\n4.5,2024-04-01\n")

        self.assertEqual(column(report, 1)["type"], "string")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "index": 1,
                    "name": "n",
                    "expected_type": "float",
                    "actual_type": "string",
                    "value": "abc",
                },
                {
                    "line": 3,
                    "index": 2,
                    "name": "d",
                    "expected_type": "iso_date",
                    "actual_type": "string",
                    "value": "2024-02-30",
                },
            ],
        )
        self.assertIs(report["ok"], False)

    def test_tie_goes_to_first_seen_type(self) -> None:
        drift = profile_csv("a\n1\nx\n")["anomalies"]["type_drift"]

        self.assertEqual([(d["line"], d["expected_type"]) for d in drift], [(3, "int")])
        self.assertEqual(profile_csv("a\nx\n1\n")["anomalies"]["type_drift"], [])

    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n\n4,5,6\n")

        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected_fields": 2, "actual_fields": 1},
                {"line": 4, "expected_fields": 2, "actual_fields": 0},
                {"line": 5, "expected_fields": 2, "actual_fields": 3},
            ],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(column(report, 2)["null_count"], 1)

    def test_line_numbers_with_multiline_fields_and_crlf(self) -> None:
        report = profile_csv('a,b\r\n"x\r\ny",1\r\nz\r\n')

        self.assertEqual([r["line"] for r in report["anomalies"]["ragged_rows"]], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id\n1,x,2\n")

        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "line": 2, "columns": [1, 3]}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,x\n")

        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"index": 2, "name": "b", "null_rate": 0.5, "null_lines": [2]}],
        )

    def test_blank_line_is_null_in_single_column(self) -> None:
        report = profile_csv("a\n1\n\n2\n")

        self.assertEqual(report["row_count"], 3)
        self.assertEqual(column(report)["null_count"], 1)
        self.assertEqual(report["anomalies"]["ragged_rows"], [])


class TestEmptyAndErrors(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual((report["row_count"], report["columns"]), (0, []))
                self.assertEqual(report["anomalies"], NO_ANOMALIES)
                self.assertIs(report["ok"], True)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n", high_null_threshold=0)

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

    def test_type_errors(self) -> None:
        for kwargs in ({"delimiter": 1}, {"high_null_threshold": True}, {"high_null_threshold": "1"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                profile_csv("a\n", **kwargs)
        with self.assertRaises(TypeError):
            profile_csv(b"a\n")

    def test_value_errors(self) -> None:
        bad = (
            {"delimiter": ""},
            {"delimiter": ",,"},
            {"delimiter": '"'},
            {"delimiter": "\n"},
            {"high_null_threshold": -0.1},
            {"high_null_threshold": 1.1},
            {"high_null_threshold": float("nan")},
        )
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                profile_csv("a\n", **kwargs)

    def test_unparseable_csv_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n" + "x" * 200_000 + "\n")


if __name__ == "__main__":
    unittest.main()
