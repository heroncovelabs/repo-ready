import json
import unittest

from repo_ready.csv_profiler_m23_d09 import profile_csv

NO_ANOMALIES = {
    "ragged_rows": [],
    "duplicate_headers": [],
    "high_null_columns": [],
    "type_drift_rows": [],
}


def column_facts(report: dict) -> list[tuple]:
    return [(c["name"], c["type"], c["min"], c["max"]) for c in report["columns"]]


class TestTypes(unittest.TestCase):
    def test_each_type_and_bounds(self) -> None:
        report = profile_csv(
            "i,f,b,d,s\n"
            "10,1.5,true,2024-02-29,pear\n"
            "-2,3,FALSE,2023-12-31,apple\n"
        )

        self.assertEqual(
            column_facts(report),
            [
                ("i", "int", -2, 10),
                ("f", "float", 1.5, 3.0),
                ("b", "bool", False, True),
                ("d", "iso_date", "2023-12-31", "2024-02-29"),
                ("s", "string", "apple", "pear"),
            ],
        )
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_null_rate_and_distinct_count(self) -> None:
        report = profile_csv("a,b\n1,x\n,x\n1,y\n2,x\n")

        first, second = report["columns"]
        self.assertEqual(
            (first["null_count"], first["null_rate"], first["distinct_count"]), (1, 0.25, 2)
        )
        self.assertEqual((second["null_count"], second["distinct_count"]), (0, 2))

    def test_invalid_dates_and_non_finite_numbers_are_strings(self) -> None:
        report = profile_csv("d,n,w\n2023-02-29,nan, 1\n2024-13-01,1e999, 2\n")

        self.assertEqual([c["type"] for c in report["columns"]], ["string"] * 3)

    def test_mixed_types_report_drift_lines(self) -> None:
        report = profile_csv("n,d\n1,2024-01-01\nabc,2024-01-02\n3,soon\n4,2024-01-04\n")

        self.assertEqual(
            column_facts(report),
            [("n", "int", 1, 4), ("d", "iso_date", "2024-01-01", "2024-01-04")],
        )
        self.assertEqual(
            report["anomalies"]["type_drift_rows"],
            [
                {
                    "line": 3,
                    "index": 1,
                    "column": "n",
                    "expected": "int",
                    "actual": "string",
                    "value": "abc",
                },
                {
                    "line": 4,
                    "index": 2,
                    "column": "d",
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "soon",
                },
            ],
        )

    def test_no_majority_is_string_without_drift(self) -> None:
        report = profile_csv("a\n1\nx\n")

        self.assertEqual(column_facts(report), [("a", "string", "1", "x")])
        self.assertEqual(report["anomalies"]["type_drift_rows"], [])


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_use_physical_start_lines(self) -> None:
        report = profile_csv('a,b\r\n"x\r\ny",1\r\n\r\nonly\r\np,2,extra\r\n')

        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 5, "expected": 2, "actual": 1},
                {"line": 6, "expected": 2, "actual": 3},
            ],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["columns"][1]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id\n1,a,2\n")

        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "line": 2, "columns": [1, 3]}],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3])
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])

    def test_high_null_is_strictly_above_threshold(self) -> None:
        text = "a,b\n1,\n,\n"

        self.assertEqual(
            profile_csv(text)["anomalies"]["high_null_columns"],
            [{"index": 2, "name": "b", "line": 1, "null_rate": 1.0}],
        )
        lowered = profile_csv(text, null_threshold=0.4)["anomalies"]["high_null_columns"]
        self.assertEqual([item["name"] for item in lowered], ["a", "b"])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_and_blank_text(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")

        self.assertEqual(column_facts(report), [("a", "string", None, None), ("b", "string", None, None)])
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"], NO_ANOMALIES)


class TestDialectAndReport(unittest.TestCase):
    def test_delimiter_detection(self) -> None:
        for delimiter in (",", ";", "\t", "|"):
            report = profile_csv(f"a{delimiter}b\n1{delimiter}2\n")
            self.assertEqual(report["dialect"], {"delimiter": delimiter, "quotechar": '"'})
            self.assertEqual(len(report["columns"]), 2)

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n", delimiter=",")

        self.assertEqual([c["name"] for c in report["columns"]], ["a;b"])

    def test_report_is_deterministic_and_serializable(self) -> None:
        text = "z,a\n1,\nx,2\n3\n"

        first = profile_csv(text)

        self.assertEqual(json.loads(json.dumps(first, allow_nan=False)), first)
        self.assertEqual(first, profile_csv(text))
        self.assertEqual([c["name"] for c in first["columns"]], ["z", "a"])


class TestErrors(unittest.TestCase):
    def test_wrong_types(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a\n")
        with self.assertRaises(TypeError):
            profile_csv("a\n", delimiter=1)
        for value in (True, "0.5", None):
            with self.assertRaises(TypeError):
                profile_csv("a\n", null_threshold=value)

    def test_bad_values(self) -> None:
        for delimiter in ("", ",,", '"', "\n", "\r"):
            with self.assertRaises(ValueError):
                profile_csv("a\n", delimiter=delimiter)
        for value in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                profile_csv("a\n", null_threshold=value)

    def test_unparsable_csv(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            profile_csv("a\n" + "x" * 200_000 + "\n")


if __name__ == "__main__":
    unittest.main()
