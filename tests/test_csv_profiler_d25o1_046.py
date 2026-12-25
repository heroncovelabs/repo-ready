import json
import unittest

from repo_ready.csv_profiler_d25o1_046 import classify_value, profile_csv


def by_kind(report: dict, kind: str) -> list[dict]:
    return [a for a in report["anomalies"] if a["kind"] == kind]


class ClassifyValueTestCase(unittest.TestCase):
    def test_kinds(self) -> None:
        cases = {
            "": "null",
            " NA ": "null",
            "null": "null",
            "True": "bool",
            "-42": "int",
            "3.5": "float",
            "1e3": "float",
            "1e999": "string",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "hello": "string",
        }
        for value, kind in cases.items():
            with self.subTest(value=value):
                self.assertEqual(classify_value(value), kind)


class ProfileCsvTestCase(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = "id,price,active,name\n3,1.5,true,bob\n1,2,false,amy\n2,,true,amy\n"
        report = profile_csv(text)
        self.assertEqual(report["dialect"], {"delimiter": ",", "quotechar": '"', "header_line": 1})
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            report["columns"],
            [
                {"index": 0, "name": "id", "type": "int", "null_count": 0, "null_rate": 0.0,
                 "distinct_count": 3, "min": 1, "max": 3},
                {"index": 1, "name": "price", "type": "float", "null_count": 1, "null_rate": 0.333333,
                 "distinct_count": 2, "min": 1.5, "max": 2.0},
                {"index": 2, "name": "active", "type": "bool", "null_count": 0, "null_rate": 0.0,
                 "distinct_count": 2, "min": False, "max": True},
                {"index": 3, "name": "name", "type": "string", "null_count": 0, "null_rate": 0.0,
                 "distinct_count": 2, "min": "amy", "max": "bob"},
            ],
        )
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-12-31\n2024-02-30\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(
            by_kind(report, "type_drift"),
            [{"kind": "type_drift", "line": 4, "column": "day", "index": 0,
              "expected": "iso_date", "found": "string", "value": "2024-02-30"}],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty\n1\n2\nmany\n4\n2024-01-01\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual((report["columns"][0]["min"], report["columns"][0]["max"]), (1, 4))
        drift = by_kind(report, "type_drift")
        self.assertEqual([(a["line"], a["found"]) for a in drift], [(4, "string"), (6, "iso_date")])

    def test_no_majority_falls_back_to_string(self) -> None:
        report = profile_csv("v\n1\nx\ntrue\n")
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["anomalies"], [])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            by_kind(report, "ragged_row"),
            [
                {"kind": "ragged_row", "line": 3, "index": None, "expected": 3, "found": 2},
                {"kind": "ragged_row", "line": 5, "index": None, "expected": 3, "found": 4},
            ],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_line_numbers_follow_multiline_quoted_fields(self) -> None:
        text = 'n,note\n1,"two\nlines"\n2,ok,extra\n'
        report = profile_csv(text)
        self.assertEqual([a["line"] for a in by_kind(report, "ragged_row")], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id, name\n1,a,2,b\n")
        self.assertEqual(report["dialect"]["header_line"], 2)
        self.assertEqual(
            report["anomalies"],
            [
                {"kind": "duplicate_header", "line": 2, "column": "id", "index": 0, "indexes": [0, 2]},
                {"kind": "duplicate_header", "line": 2, "column": "name", "index": 1, "indexes": [1, 3]},
            ],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id", "name"])

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,NULL\n3,x\n")
        self.assertEqual(
            by_kind(report, "high_null"),
            [{"kind": "high_null", "line": 1, "column": "b", "index": 1,
              "null_rate": 0.666667, "null_lines": [2, 3]}],
        )
        self.assertEqual(by_kind(profile_csv("a,b\n1,\n2,NULL\n3,x\n", null_threshold=0.7), "high_null"), [])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], [])
                self.assertIsNone(report["dialect"]["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertIsNone(report["columns"][0]["min"])

    def test_sniffs_and_accepts_delimiters(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n3;4\n")["dialect"]["delimiter"], ";")
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])

    def test_rejects_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)

    def test_report_is_deterministic_json(self) -> None:
        text = "id,id,when\n1,x,2024-01-01\n2,,\nbad,y,2024-01-02,extra\n"
        first = json.dumps(profile_csv(text), sort_keys=True, allow_nan=False)
        second = json.dumps(profile_csv(text), sort_keys=True, allow_nan=False)
        self.assertEqual(first, second)
        lines = [a["line"] for a in profile_csv(text)["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
