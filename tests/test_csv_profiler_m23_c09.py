import json
import unittest

from repo_ready.csv_profiler_m23_c09 import profile_csv


def column(text: str) -> dict:
    """Profile a one-column document and return its column summary."""
    return profile_csv(text)["columns"][0]


class TestTypes(unittest.TestCase):
    def test_each_type_with_bounds(self) -> None:
        text = (
            "i,f,b,d,s\n"
            "10,1.5,true,2024-03-01,pear\n"
            "-2,2e3,FALSE,2023-12-31,apple\n"
            "10,-.5,True,2024-02-29,pear\n"
        )

        columns = profile_csv(text)["columns"]

        self.assertEqual(
            [(c["type"], c["min"], c["max"], c["distinct_count"]) for c in columns],
            [
                ("int", -2, 10, 2),
                ("float", -0.5, 2000.0, 3),
                ("bool", False, True, 3),
                ("iso_date", "2023-12-31", "2024-03-01", 3),
                ("string", "apple", "pear", 2),
            ],
        )

    def test_int_and_float_mix_is_float_without_drift(self) -> None:
        report = profile_csv("n\n1\n2.5\n3\n")

        self.assertEqual(report["columns"][0]["type"], "float")
        self.assertEqual(report["columns"][0]["min"], 1.0)
        self.assertIsInstance(report["columns"][0]["min"], float)
        self.assertEqual(report["type_drift_rows"], [])

    def test_invalid_dates_and_non_finite_numbers_are_strings(self) -> None:
        for value in ("2023-02-29", "2024-13-01", "nan", "inf", "1e999", " 1"):
            with self.subTest(value=value):
                self.assertEqual(column(f"v\n{value}\n")["type"], "string")

    def test_compact_date_is_int_not_iso_date(self) -> None:
        self.assertEqual(column("v\n20240101\n")["type"], "int")

    def test_very_large_integers(self) -> None:
        self.assertEqual(column("v\n" + "9" * 5000 + "\n")["type"], "string")
        huge = "1" + "0" * 400
        summary = column(f"v\n{huge}\n0.5\n")
        self.assertEqual(summary["max"], 10**400)
        json.dumps(summary, allow_nan=False)


class TestNulls(unittest.TestCase):
    def test_null_rate_and_high_null_lines(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n4,y\n")

        self.assertEqual(report["columns"][1]["null_count"], 2)
        self.assertEqual(report["columns"][1]["null_rate"], 0.5)
        self.assertEqual(
            report["high_null_columns"],
            [{"column": 2, "name": "b", "null_rate": 0.5, "lines": [2, 3]}],
        )
        self.assertIs(report["ok"], False)

    def test_threshold(self) -> None:
        text = "a,b\n1,\n2,x\n"

        self.assertEqual(profile_csv(text, high_null_threshold=0.51)["high_null_columns"], [])
        flagged = profile_csv(text, high_null_threshold=0)["high_null_columns"]
        self.assertEqual([item["name"] for item in flagged], ["b"])

    def test_all_null_column(self) -> None:
        summary = profile_csv("a,b\n1,\n")["columns"][1]

        self.assertEqual(summary["type"], "string")
        self.assertEqual(summary["null_rate"], 1.0)
        self.assertEqual(summary["distinct_count"], 0)
        self.assertIsNone(summary["min"])
        self.assertIsNone(summary["max"])

    def test_blank_line_in_one_column_file_is_null(self) -> None:
        report = profile_csv("a\n1\n\n2\n")

        self.assertEqual(report["columns"][0]["null_count"], 1)
        self.assertEqual(report["ragged_rows"], [])


class TestDrift(unittest.TestCase):
    def test_mixed_types(self) -> None:
        report = profile_csv("id,when\n1,2024-01-01\nabc,2024-01-02\n3,soon\n4,2024-01-04\n")

        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        self.assertEqual(
            report["type_drift_rows"],
            [
                {
                    "line": 3,
                    "column": 1,
                    "name": "id",
                    "expected_type": "int",
                    "found_type": "string",
                    "value": "abc",
                },
                {
                    "line": 4,
                    "column": 2,
                    "name": "when",
                    "expected_type": "iso_date",
                    "found_type": "string",
                    "value": "soon",
                },
            ],
        )

    def test_tie_goes_to_first_seen_kind(self) -> None:
        drift = profile_csv("v\nx\n1\n")["type_drift_rows"]

        self.assertEqual([(d["line"], d["expected_type"]) for d in drift], [(3, "string")])

    def test_line_numbers_after_multiline_field(self) -> None:
        report = profile_csv('a,b\r\n1,"x\r\ny"\r\noops,z\r\n2,w\r\n3\r\n')

        self.assertEqual([d["line"] for d in report["type_drift_rows"]], [4])
        self.assertEqual([r["line"] for r in report["ragged_rows"]], [6])


class TestStructure(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n4,5,6\n\n")

        self.assertEqual(
            report["ragged_rows"],
            [
                {"line": 3, "expected": 2, "actual": 1},
                {"line": 4, "expected": 2, "actual": 3},
                {"line": 5, "expected": 2, "actual": 0},
            ],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(report["columns"][1]["null_count"], 2)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("b,a,b,a,c\n1,2,3,4,5\n")

        self.assertEqual(
            report["duplicate_headers"],
            [
                {"line": 1, "name": "b", "columns": [1, 3]},
                {"line": 1, "name": "a", "columns": [2, 4]},
            ],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["b", "a", "b", "a", "c"])
        self.assertIs(report["ok"], False)

    def test_empty_input(self) -> None:
        self.assertEqual(
            profile_csv(""),
            {
                "dialect": {"delimiter": ",", "quotechar": '"'},
                "row_count": 0,
                "column_count": 0,
                "columns": [],
                "duplicate_headers": [],
                "ragged_rows": [],
                "high_null_columns": [],
                "type_drift_rows": [],
                "ok": True,
            },
        )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")

        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertIs(report["ok"], True)


class TestDialectAndReport(unittest.TestCase):
    def test_delimiter_detection(self) -> None:
        for delimiter in (",", ";", "\t", "|"):
            with self.subTest(delimiter=delimiter):
                report = profile_csv(f"a{delimiter}b\n1{delimiter}2\n")
                self.assertEqual(report["dialect"]["delimiter"], delimiter)
                self.assertEqual(report["column_count"], 2)

    def test_quoted_delimiter_does_not_mislead_detection(self) -> None:
        report = profile_csv('"x,y";z\n1;2\n')

        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["columns"][0]["name"], "x,y")

    def test_explicit_delimiter(self) -> None:
        self.assertEqual(profile_csv("a;b\n", delimiter=",")["column_count"], 1)

    def test_report_is_deterministic_and_serializable(self) -> None:
        text = "a,b\n1,true\n,x\n"

        first = json.dumps(profile_csv(text), allow_nan=False)

        self.assertEqual(first, json.dumps(profile_csv(text), allow_nan=False))


class TestErrors(unittest.TestCase):
    def test_wrong_types(self) -> None:
        for kwargs in ({"delimiter": 1}, {"high_null_threshold": True}):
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
            {"high_null_threshold": -0.1},
            {"high_null_threshold": 1.1},
            {"high_null_threshold": float("nan")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                profile_csv("a\n", **kwargs)

    def test_unparseable_csv(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            profile_csv("a\n" + "x" * 200_000 + "\n")


if __name__ == "__main__":
    unittest.main()
