import json
import unittest

from repo_ready.csv_profiler_d27o10c_228 import profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class TestCsvProfiler(unittest.TestCase):
    def test_mixed_types_and_stats(self):
        text = (
            "id,price,active,joined,label\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2,false,2023-05-06,beta\n"
            "3,,TRUE,2025-12-31,alpha\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([c["name"] for c in report["columns"]],
                         ["id", "price", "active", "joined", "label"])
        self.assertEqual(_col(report, "id")["type"], "int")
        self.assertEqual((_col(report, "id")["min"], _col(report, "id")["max"]), (1, 3))
        price = _col(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual(price["null_count"], 1)
        self.assertAlmostEqual(price["null_rate"], 1 / 3, places=6)
        self.assertEqual((price["min"], price["max"]), (1.5, 2.0))
        self.assertEqual(_col(report, "active")["type"], "bool")
        self.assertIsNone(_col(report, "active")["min"])
        self.assertEqual(_col(report, "label")["type"], "string")
        self.assertEqual(_col(report, "label")["distinct_count"], 2)
        self.assertEqual(report["issues"]["type_drift_rows"], [])

    def test_iso_dates(self):
        text = "d\n2024-02-29\n2023-01-01\n\n2025-06-15\n"
        report = profile_csv(text)
        col = _col(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-01-01", "2025-06-15"))
        self.assertEqual(report["row_count"], 3)

    def test_invalid_calendar_date_is_string(self):
        report = profile_csv("d\n2024-02-30\n2024-01-01\n")
        self.assertEqual(_col(report, "d")["type"], "string")

    def test_int_column_with_float_is_float(self):
        self.assertEqual(_col(profile_csv("n\n1\n2.5\n"), "n")["type"], "float")

    def test_nan_and_inf_are_strings(self):
        self.assertEqual(_col(profile_csv("n\nnan\ninf\n"), "n")["type"], "string")

    def test_ragged_rows_with_line_numbers(self):
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["issues"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )
        # the short row's missing cell counts as null
        self.assertEqual(_col(report, "c")["null_count"], 1)

    def test_ragged_line_numbers_with_quoted_multiline_field(self):
        text = 'a,b\n"x\ny",1\n2\n'
        report = profile_csv(text)
        self.assertEqual(report["issues"]["ragged_rows"],
                         [{"line": 4, "expected": 2, "actual": 1}])

    def test_blank_lines_are_skipped_but_counted(self):
        text = "a,b\n\n1,2\n\n3\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["issues"]["ragged_rows"],
                         [{"line": 5, "expected": 2, "actual": 1}])

    def test_duplicate_headers(self):
        text = "a,b,a\n1,2,3\n"
        report = profile_csv(text)
        self.assertEqual(
            report["issues"]["duplicate_headers"],
            [{"name": "a", "line": 1, "indices": [0, 2]}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b", "a"])

    def test_high_null_columns(self):
        text = "x,y\n1,\n2,\n3,5\n"
        report = profile_csv(text, high_null_threshold=0.5)
        self.assertEqual(
            report["issues"]["high_null_columns"],
            [{"index": 1, "name": "y", "null_rate": round(2 / 3, 6)}],
        )
        self.assertEqual(profile_csv(text, high_null_threshold=1.0)["issues"]["high_null_columns"], [])

    def test_type_drift_rows(self):
        text = "id,score\n1,10\n2,abc\n3,12\n4,13.5\n"
        report = profile_csv(text)
        drift = report["issues"]["type_drift_rows"]
        self.assertEqual(
            drift,
            [
                {"line": 3, "index": 1, "column": "score", "expected": "int",
                 "actual": "string", "value": "abc"},
                {"line": 5, "index": 1, "column": "score", "expected": "int",
                 "actual": "float", "value": "13.5"},
            ],
        )
        self.assertEqual(_col(report, "score")["type"], "string")

    def test_empty_inputs(self):
        for text in ("", "\n\n", "\r\n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["issues"]["ragged_rows"], [])

    def test_header_only(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        col = _col(report, "a")
        self.assertEqual((col["type"], col["null_rate"], col["distinct_count"]), ("string", 0.0, 0))
        self.assertIsNone(col["min"])

    def test_all_null_column(self):
        report = profile_csv("a,b\n1,\n2,  \n")
        col = _col(report, "b")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 1.0)
        self.assertEqual(col["distinct_count"], 0)
        self.assertEqual(report["issues"]["high_null_columns"][0]["name"], "b")

    def test_explicit_delimiter_and_sniffing(self):
        text = "a;b\n1;2\n"
        self.assertEqual(profile_csv(text)["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter="|")["dialect"]["delimiter"], "|")
        self.assertEqual(profile_csv("single\n1\n")["dialect"]["delimiter"], ",")

    def test_report_is_json_serializable_and_deterministic(self):
        text = "a,b,a\n1,x,2\n3,\n2024-01-01,\n"
        first = profile_csv(text)
        self.assertEqual(first, profile_csv(text))
        self.assertEqual(json.loads(json.dumps(first)), first)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=-0.1)
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="ab")

    def test_malformed_csv_reports_line(self):
        with self.assertRaises(ValueError) as ctx:
            profile_csv('a,b\n"x"y,2\n')
        self.assertIn("line", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
