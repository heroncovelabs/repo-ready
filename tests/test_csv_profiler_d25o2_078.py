import json
import unittest

from repo_ready.csv_profiler_d25o2_078 import profile_csv


def issues_of(report: dict, kind: str) -> list[dict]:
    return [issue for issue in report["issues"] if issue["kind"] == kind]


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "3,1.5,true,2024-01-31,bob\n"
            "1,-2,False,2023-12-01,alice\n"
            "2,1e3,TRUE,2024-02-29,carol\n"
        )
        report = profile_csv(text)
        columns = {c["name"]: c for c in report["columns"]}
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [c["type"] for c in report["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual((columns["id"]["min"], columns["id"]["max"]), (1, 3))
        self.assertEqual((columns["price"]["min"], columns["price"]["max"]), (-2.0, 1000.0))
        self.assertEqual((columns["active"]["min"], columns["active"]["max"]), (False, True))
        self.assertEqual(
            (columns["joined"]["min"], columns["joined"]["max"]),
            ("2023-12-01", "2024-02-29"),
        )
        self.assertEqual((columns["name"]["min"], columns["name"]["max"]), ("alice", "carol"))
        self.assertEqual(columns["active"]["distinct_count"], 3)
        self.assertEqual(report["issues"], [])

    def test_iso_dates_must_be_valid_calendar_dates(self) -> None:
        text = (
            "d\n2024-02-29\n2024-03-01\n2024-03-02\n"
            "2023-02-29\n2024-13-01\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["columns"][0]["type"], "string")
        drift = issues_of(report, "type_drift")
        self.assertEqual([i["line"] for i in drift], [5, 6])
        self.assertEqual({(i["expected"], i["found"]) for i in drift}, {("iso_date", "string")})
        valid = profile_csv("d\n2024-03-02\n2024-02-29\n")["columns"][0]
        self.assertEqual(
            (valid["type"], valid["min"], valid["max"]),
            ("iso_date", "2024-02-29", "2024-03-02"),
        )

    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "qty,ratio\n1,0.5\n2,1\nthree,2\n4,\n"
        report = profile_csv(text)
        qty, ratio = report["columns"]
        self.assertEqual(qty["type"], "string")
        self.assertEqual((qty["min"], qty["max"]), ("1", "three"))
        self.assertEqual(ratio["type"], "float")
        self.assertEqual((ratio["min"], ratio["max"]), (0.5, 2.0))
        self.assertEqual(
            issues_of(report, "type_drift"),
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "column": "qty",
                    "column_index": 0,
                    "expected": "int",
                    "found": "string",
                    "value": "three",
                }
            ],
        )

    def test_null_rates_and_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n,null\n4,x\n"
        report = profile_csv(text)
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"]), (1, 0.25))
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(
            issues_of(report, "high_null"),
            [{"kind": "high_null", "line": 1, "column": "b", "column_index": 1, "null_rate": 0.75}],
        )

    def test_ragged_rows_with_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            issues_of(report, "ragged_row"),
            [
                {"kind": "ragged_row", "line": 4, "expected_fields": 3, "found_fields": 2},
                {"kind": "ragged_row", "line": 5, "expected_fields": 3, "found_fields": 4},
            ],
        )
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_multiline_quoted_field_keeps_start_lines(self) -> None:
        text = 'id,note\n1,"line one\nline two"\nx,ok\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual([i["line"] for i in issues_of(report, "type_drift")], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,id\n1,a,2,b,3\n")
        self.assertEqual(
            issues_of(report, "duplicate_header"),
            [
                {
                    "kind": "duplicate_header",
                    "line": 2,
                    "column": "id",
                    "column_index": 2,
                    "column_indexes": [0, 2, 4],
                },
                {
                    "kind": "duplicate_header",
                    "line": 2,
                    "column": "name",
                    "column_index": 3,
                    "column_indexes": [1, 3],
                },
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            report = profile_csv(text)
            self.assertEqual(report["header"], [])
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["issues"], [])
            self.assertEqual(report["row_count"], 0)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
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
            },
        )
        self.assertEqual(report["issues"], [])

    def test_detects_delimiter(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv("a|b\n1|2\n")["dialect"]["delimiter"], "|")
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["delimiter"], ",")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "x,x,y\n1,2\r\nfoo,2024-01-01,true,9\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        lines = [i["line"] for i in json.loads(first)["issues"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
