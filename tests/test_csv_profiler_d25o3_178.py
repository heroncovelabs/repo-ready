import json
import unittest

from repo_ready.csv_profiler_d25o3_178 import classify, profile_csv


class TestClassify(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertIsNone(classify(""))
        self.assertIsNone(classify("N/A"))
        self.assertEqual(classify("TRUE"), "bool")
        self.assertEqual(classify("-12"), "int")
        self.assertEqual(classify("3.5e2"), "float")
        self.assertEqual(classify("2024-02-29"), "iso_date")
        self.assertEqual(classify("2023-02-29"), "string")
        self.assertEqual(classify("nan"), "string")


class TestProfileCsv(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["header"], [])
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(
                report["anomalies"],
                {"duplicate_headers": [], "ragged_rows": [], "high_null_columns": [], "type_drift": []},
            )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_type_inference_and_bounds(self) -> None:
        text = "id,score,active,joined,name\n1,2.5,true,2024-01-31,bob\n3,1,False,2023-12-01,amy\n2,,true,,bob\n"
        report = profile_csv(text)
        self.assertEqual(report["dialect"]["delimiter"], ",")
        self.assertEqual(
            report["columns"],
            [
                {"index": 1, "name": "id", "type": "int", "null_count": 0, "null_rate": 0.0,
                 "distinct_count": 3, "min": 1, "max": 3},
                {"index": 2, "name": "score", "type": "float", "null_count": 1, "null_rate": 0.333333,
                 "distinct_count": 2, "min": 1.0, "max": 2.5},
                {"index": 3, "name": "active", "type": "bool", "null_count": 0, "null_rate": 0.0,
                 "distinct_count": 2, "min": False, "max": True},
                {"index": 4, "name": "joined", "type": "iso_date", "null_count": 1, "null_rate": 0.333333,
                 "distinct_count": 2, "min": "2023-12-01", "max": "2024-01-31"},
                {"index": 5, "name": "name", "type": "string", "null_count": 0, "null_rate": 0.0,
                 "distinct_count": 2, "min": "amy", "max": "bob"},
            ],
        )
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,when\n1,2024-01-01\n2,2024-01-02\nmany,soon\n4,2024-13-01\n5,2024-01-03\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual(report["columns"][0]["max"], 5)
        self.assertEqual(report["columns"][1]["type"], "iso_date")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 4, "index": 1, "name": "qty", "expected": "int", "actual": "string", "value": "many"},
                {"line": 4, "index": 2, "name": "when", "expected": "iso_date", "actual": "string",
                 "value": "soon"},
                {"line": 5, "index": 2, "name": "when", "expected": "iso_date", "actual": "string",
                 "value": "2024-13-01"},
            ],
        )

    def test_ragged_rows_and_high_null(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n10,,\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}, {"line": 5, "expected": 3, "actual": 4}],
        )
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"index": 3, "name": "c", "null_rate": 0.5, "lines": [3, 6]}],
        )

    def test_multiline_field_line_numbers(self) -> None:
        text = 'n,note\n1,"two\nlines"\n2,ok\nx,ok\n'
        report = profile_csv(text)
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 5)

    def test_tie_prefers_more_general_type(self) -> None:
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 2)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 2, "positions": [1, 3]},
                {"name": "name", "line": 2, "positions": [2, 4]},
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_sniffs_semicolon_and_explicit_delimiter(self) -> None:
        text = "a;b\n1;x\n2;y\n"
        self.assertEqual(profile_csv(text)["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv(text, delimiter=";")["header"], ["a", "b"])

    def test_report_is_deterministic_json(self) -> None:
        text = "a,b,a\n1,,x\n2.5,true\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))


if __name__ == "__main__":
    unittest.main()
