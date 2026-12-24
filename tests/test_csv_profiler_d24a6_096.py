import json
import unittest

from repo_ready.csv_profiler_d24a6_096 import classify, profile_csv


def issues_of(report, kind):
    return [issue for issue in report["issues"] if issue["kind"] == kind]


class ClassifyTestCase(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(classify("-42"), "int")
        self.assertEqual(classify("3.5"), "float")
        self.assertEqual(classify("1e3"), "float")
        self.assertEqual(classify("TRUE"), "bool")
        self.assertEqual(classify("2024-02-29"), "iso_date")
        self.assertEqual(classify("2023-02-29"), "string")
        self.assertEqual(classify("nan"), "string")
        self.assertEqual(classify("hello"), "string")


class ProfileCsvTestCase(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["columns"], [])
        self.assertEqual(
            profile_csv(""),
            {
                "dialect": {"delimiter": ","},
                "header_line": None,
                "row_count": 0,
                "columns": [],
                "issues": [],
            },
        )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["header_line"], 1)
        self.assertEqual([column["name"] for column in report["columns"]], ["a", "b"])
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertEqual(report["issues"], [])

    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "3,9.5,true,2024-03-01,bob\n"
            "1,2,False,2023-12-31,alice\n"
            "2,10.25,true,2024-01-15,carol\n"
        )
        columns = profile_csv(text)["columns"]
        self.assertEqual(
            [(c["name"], c["type"], c["min"], c["max"]) for c in columns],
            [
                ("id", "int", 1, 3),
                ("price", "float", 2.0, 10.25),
                ("active", "bool", False, True),
                ("joined", "iso_date", "2023-12-31", "2024-03-01"),
                ("name", "string", "alice", "carol"),
            ],
        )
        self.assertEqual([c["position"] for c in columns], [1, 2, 3, 4, 5])
        self.assertEqual(columns[2]["distinct_count"], 2)
        self.assertEqual(columns[4]["distinct_count"], 3)
        self.assertEqual(columns[1]["type_counts"], {"int": 1, "float": 2})

    def test_iso_dates_with_invalid_date_drift(self) -> None:
        text = "day\n2024-01-02\n2024-13-01\n2023-11-30\n"
        report = profile_csv(text)
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-11-30", "2024-01-02"))
        drift = issues_of(report, "type_drift")
        self.assertEqual([(i["line"], i["position"], i["column"]) for i in drift], [(3, 1, "day")])

    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "qty,label\n1,a\n2,b\nmany,c\n4,7\n"
        report = profile_csv(text)
        qty, label = report["columns"]
        self.assertEqual(qty["type"], "int")
        self.assertEqual((qty["min"], qty["max"]), (1, 4))
        self.assertEqual(qty["distinct_count"], 4)
        self.assertEqual(label["type"], "string")
        drift = issues_of(report, "type_drift")
        self.assertEqual([(i["line"], i["column"]) for i in drift], [(4, "qty"), (5, "label")])

    def test_nulls_and_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,n/a\n,x\n"
        report = profile_csv(text, high_null_threshold=0.5)
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"]), (1, 0.25))
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        high = issues_of(report, "high_null")
        self.assertEqual([(i["line"], i["column"]) for i in high], [(1, "b")])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = issues_of(report, "ragged_row")
        self.assertEqual([i["line"] for i in ragged], [3, 4])
        self.assertIn("expected 3 fields, got 2", ragged[0]["message"])
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_line_numbers_skip_blank_lines_and_multiline_fields(self) -> None:
        text = '\nname,n\n"multi\nline",1\n\nx\n'
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual([i["line"] for i in issues_of(report, "ragged_row")], [6])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,id\n1,a,2,b,3\n")
        duplicates = issues_of(report, "duplicate_header")
        self.assertEqual(
            [(i["line"], i["position"], i["column"]) for i in duplicates],
            [(1, 3, "id"), (1, 4, "name"), (1, 5, "id")],
        )
        self.assertEqual(len(report["columns"]), 5)
        self.assertEqual(report["columns"][2]["min"], 2)

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "string"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "a,a,b\n1,x,2024-01-01\n2.5\n,,\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        self.assertEqual(json.loads(json.dumps(first)), first)
        lines = [(i["line"], i["kind"]) for i in first["issues"]]
        self.assertEqual(lines, sorted(lines, key=lambda pair: pair[0]))


if __name__ == "__main__":
    unittest.main()
