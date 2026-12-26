import json
import unittest

from repo_ready.csv_profiler_d26o7c_151 import CsvProfileError, profile_csv


def column_types(report: dict) -> list[str]:
    return [column["type"] for column in report["columns"]]


def of_kind(report: dict, kind: str) -> list[dict]:
    return [item for item in report["anomalies"] if item["kind"] == kind]


class TestSchema(unittest.TestCase):
    def test_types_bounds_and_distinct_counts(self) -> None:
        text = (
            "i,f,b,d,s\n"
            "10,1,true,2024-02-29,pear\n"
            "-2,2.5,FALSE,2023-12-31,apple\n"
            "10,1e1,True,2024-01-01,pear\n"
        )

        report = profile_csv(text)

        self.assertEqual(column_types(report), ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual(
            [(c["min"], c["max"], c["distinct_count"]) for c in report["columns"]],
            [
                (-2, 10, 2),
                (1.0, 10.0, 3),
                (False, True, 3),
                ("2023-12-31", "2024-02-29", 3),
                ("apple", "pear", 2),
            ],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])
        self.assertEqual(report["anomalies"], [])

    def test_invalid_dates_and_non_finite_numbers_are_strings(self) -> None:
        report = profile_csv("a,b,c,d\n2023-02-29,nan,1e999, 1\n")

        self.assertEqual(column_types(report), ["string"] * 4)

    def test_long_zero_padded_int(self) -> None:
        report = profile_csv("a,b\n-" + "0" * 5000 + "7,x\n")

        self.assertEqual(report["columns"][0]["min"], -7)

    def test_null_rate_and_all_null_column(self) -> None:
        report = profile_csv("a,b\n1,\n,\n2,\n")
        first, second = report["columns"]

        self.assertEqual((first["null_count"], first["null_rate"]), (1, 0.333333))
        self.assertEqual(
            second,
            {
                "index": 2,
                "name": "b",
                "type": "string",
                "null_count": 3,
                "null_rate": 1.0,
                "distinct_count": 0,
                "min": None,
                "max": None,
            },
        )

    def test_report_is_deterministic_json(self) -> None:
        text = "z,a\n1,x\n,2\n"

        first = profile_csv(text)

        self.assertEqual(json.loads(json.dumps(first)), first)
        self.assertEqual(json.dumps(first), json.dumps(profile_csv(text)))
        self.assertEqual([c["name"] for c in first["columns"]], ["z", "a"])


class TestAnomalies(unittest.TestCase):
    def test_mixed_types_report_drift_lines(self) -> None:
        report = profile_csv("n,x\n1,a\n2,b\noops,c\n3.5,d\n2024-01-01,e\n")

        self.assertEqual(column_types(report), ["string", "string"])
        self.assertEqual(
            [(a["line"], a["column"], a["actual_type"]) for a in report["anomalies"]],
            [(4, 1, "string"), (6, 1, "iso_date")],
        )
        self.assertEqual({a["expected_type"] for a in report["anomalies"]}, {"numeric"})

    def test_drift_tie_goes_to_first_family(self) -> None:
        report = profile_csv("a,b\ntrue,x\n1,y\n")

        self.assertEqual([a["line"] for a in of_kind(report, "type_drift")], [3])

    def test_string_dominated_column_does_not_drift(self) -> None:
        report = profile_csv("a,b\nx,1\ny,2\n3,3\n")

        self.assertEqual(report["anomalies"], [])

    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n4,5,6\n\n7,8\n")

        self.assertEqual(
            [(a["line"], a["actual_fields"]) for a in of_kind(report, "ragged_row")],
            [(3, 1), (4, 3), (5, 0)],
        )
        self.assertEqual(report["row_count"], 5)
        self.assertEqual(report["columns"][1]["null_count"], 2)

    def test_line_numbers_with_multiline_fields_and_crlf(self) -> None:
        report = profile_csv('a,b\r\n"x\r\ny",1\r\nz\r\n')

        self.assertEqual([a["line"] for a in report["anomalies"]], [4])

    def test_leading_blank_lines_keep_physical_numbers(self) -> None:
        report = profile_csv("\n\na,a\n1\n")

        self.assertEqual(
            [(a["kind"], a["line"]) for a in report["anomalies"]],
            [("ragged_row", 4), ("duplicate_header", 3), ("high_null", 3)],
        )

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,id\n1,a,2,3\n")

        self.assertEqual(
            [(a["column"], a["first_column"], a["line"]) for a in report["anomalies"]],
            [(3, 1, 1), (4, 1, 1)],
        )

    def test_high_null_threshold_is_exclusive(self) -> None:
        text = "a,b\n1,\n2,x\n"

        self.assertEqual(profile_csv(text)["anomalies"], [])
        anomaly = profile_csv(text, null_threshold=0.4)["anomalies"][0]
        self.assertEqual(
            (anomaly["kind"], anomaly["column"], anomaly["line"], anomaly["null_lines"]),
            ("high_null", 2, 1, [2]),
        )

    def test_blank_line_is_null_in_one_column_file(self) -> None:
        report = profile_csv("a\n1\n\n2\n")

        self.assertEqual(report["columns"][0]["null_count"], 1)
        self.assertEqual(report["anomalies"], [])


class TestDialectAndInput(unittest.TestCase):
    def test_delimiter_detection(self) -> None:
        for delimiter in (",", ";", "\t", "|"):
            report = profile_csv(f"a{delimiter}b\n1{delimiter}2\n")
            self.assertEqual(report["dialect"], {"delimiter": delimiter, "quotechar": '"'})
            self.assertEqual(column_types(report), ["int", "int"])

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a,b\n1,2\n", delimiter=";")

        self.assertEqual(report["column_count"], 1)

    def test_empty_inputs(self) -> None:
        for text in ("", "\n", "\r\n\r\n"):
            self.assertEqual(
                profile_csv(text),
                {
                    "dialect": {"delimiter": ",", "quotechar": '"'},
                    "row_count": 0,
                    "column_count": 0,
                    "columns": [],
                    "anomalies": [],
                },
            )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")

        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"], [])

    def test_malformed_quoting(self) -> None:
        with self.assertRaisesRegex(CsvProfileError, "line 2"):
            profile_csv('a,b\n"open,1\n')

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b")
        with self.assertRaises(TypeError):
            profile_csv("a", delimiter=1)
        for delimiter in ("", ",,", '"', "\n"):
            with self.assertRaises(ValueError):
                profile_csv("a", delimiter=delimiter)
        for threshold in (True, "0.5", None):
            with self.assertRaises(TypeError):
                profile_csv("a", null_threshold=threshold)
        for threshold in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                profile_csv("a", null_threshold=threshold)


if __name__ == "__main__":
    unittest.main()
