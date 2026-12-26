import json
import unittest

from repo_ready.csv_profiler_d26o7b_090 import profile_csv


class TestCsvProfiler(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = (
            "id,price,active,name\n"
            "1,1.5,true,alice\n"
            "2,2,false,bob\n"
            "3,,TRUE,\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["dialect"]["delimiter"], ",")
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["valid_row_count"], 3)
        cols = {c["name"]: c for c in report["columns"]}
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4])
        self.assertEqual(cols["id"]["type"], "int")
        self.assertEqual((cols["id"]["min"], cols["id"]["max"]), (1, 3))
        self.assertEqual(cols["price"]["type"], "float")
        self.assertEqual((cols["price"]["min"], cols["price"]["max"]), (1.5, 2.0))
        self.assertEqual(cols["price"]["null_count"], 1)
        self.assertAlmostEqual(cols["price"]["null_rate"], 1 / 3, places=5)
        self.assertEqual(cols["active"]["type"], "bool")
        self.assertIsNone(cols["active"]["min"])
        self.assertEqual(cols["active"]["distinct_count"], 3)
        self.assertEqual(cols["name"]["type"], "string")
        self.assertEqual(cols["name"]["null_count"], 1)
        self.assertEqual((cols["name"]["min"], cols["name"]["max"]), ("alice", "bob"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        text = "when\n2024-01-02\n2023-12-31\n\n2024-02-29\n"
        report = profile_csv(text)
        col = report["columns"][0]
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-12-31", "2024-02-29"))
        self.assertEqual(col["null_count"], 0)
        self.assertEqual(report["row_count"], 3)

    def test_invalid_iso_date_is_string(self) -> None:
        report = profile_csv("d\n2024-02-30\n2024-01-01\n")
        self.assertEqual(report["columns"][0]["type"], "string")

    def test_type_drift_reports_exact_lines(self) -> None:
        text = "n\n1\n2\nabc\n4\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][0]["type"], "string")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["value"], "abc")
        self.assertEqual(drift[0]["expected"], "int")
        self.assertEqual(drift[0]["actual"], "string")

    def test_ragged_rows_reported_with_line_numbers(self) -> None:
        text = 'a,b\n1,2\n3,4,5\n"multi\nline",6\n7\n'
        report = profile_csv(text)
        ragged = report["anomalies"]["ragged_rows"]
        self.assertEqual(
            ragged,
            [
                {"line": 3, "expected": 2, "actual": 3},
                {"line": 6, "expected": 2, "actual": 1},
            ],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(report["valid_row_count"], 2)

    def test_blank_lines_are_skipped_but_counted_for_lines(self) -> None:
        text = "a,b\n\n1,2\n3\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 4, "expected": 2, "actual": 1}],
        )

    def test_duplicate_headers(self) -> None:
        text = "id,name,id\n1,a,2\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "columns": [1, 3], "line": 1}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "column_index": 2, "null_rate": 0.666667}],
        )
        custom = profile_csv(text, high_null_threshold=0.9)
        self.assertEqual(custom["anomalies"]["high_null_columns"], [])

    def test_empty_input(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"]["ragged_rows"], [])
        self.assertEqual(report["anomalies"]["duplicate_headers"], [])

    def test_header_only_input(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)

    def test_delimiter_detection_and_override(self) -> None:
        text = "a;b;c\n1;2;3\n"
        self.assertEqual(profile_csv(text)["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a,b\n1,2\n", delimiter="|")["columns"][0]["name"], "a,b")

    def test_invalid_threshold_rejected(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)

    def test_output_is_deterministic_and_json_serializable(self) -> None:
        text = "x,y\n1,2.5\n,\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
