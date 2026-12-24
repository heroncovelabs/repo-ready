import json
import unittest

from repo_ready.csv_profiler_m23_b09 import classify_value, profile_csv


def issues_of(report: dict, kind: str) -> list[dict]:
    return [issue for issue in report["issues"] if issue["kind"] == kind]


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        cases = {
            "": "null",
            " NA ": "null",
            "null": "null",
            "True": "bool",
            "-12": "int",
            "3.5": "float",
            "1e3": "float",
            "1e999": "string",
            "inf": "string",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "2024-01-01T10:00": "string",
            "hello": "string",
        }
        for value, kind in cases.items():
            with self.subTest(value=value):
                self.assertEqual(classify_value(value), kind)


class TestColumnProfiles(unittest.TestCase):
    def test_types_bounds_and_counts(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,2.5,true,2024-01-03,bob\n"
            "2,3,false,2023-12-31,alice\n"
            "3,,true,2024-01-01,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["dialect"], {"delimiter": ","})
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["issues"], [])
        self.assertEqual(
            report["columns"],
            [
                {"index": 1, "name": "id", "type": "int", "null_count": 0, "null_rate": 0.0,
                 "distinct_count": 3, "min": 1, "max": 3},
                {"index": 2, "name": "price", "type": "float", "null_count": 1, "null_rate": 0.333333,
                 "distinct_count": 2, "min": 2.5, "max": 3.0},
                {"index": 3, "name": "active", "type": "bool", "null_count": 0, "null_rate": 0.0,
                 "distinct_count": 2, "min": False, "max": True},
                {"index": 4, "name": "joined", "type": "iso_date", "null_count": 0, "null_rate": 0.0,
                 "distinct_count": 3, "min": "2023-12-31", "max": "2024-01-03"},
                {"index": 5, "name": "name", "type": "string", "null_count": 0, "null_rate": 0.0,
                 "distinct_count": 2, "min": "alice", "max": "bob"},
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,when\n1,2024-05-01\n2,soon\nmany,2024-05-03\n4,2024-05-04\n"
        report = profile_csv(text)
        qty, when = report["columns"]
        self.assertEqual((qty["type"], qty["min"], qty["max"]), ("int", 1, 4))
        self.assertEqual((when["type"], when["min"], when["max"]), ("iso_date", "2024-05-01", "2024-05-04"))
        self.assertEqual(
            [(i["line"], i["column"], i["message"]) for i in issues_of(report, "type_drift")],
            [
                (3, "when", "expected iso_date, found string 'soon'"),
                (4, "qty", "expected int, found string 'many'"),
            ],
        )

    def test_tie_resolves_to_string_without_drift(self) -> None:
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["issues"], [])

    def test_all_null_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,NULL\n")
        column = report["columns"][1]
        self.assertEqual((column["type"], column["null_rate"], column["min"]), ("string", 1.0, None))
        self.assertEqual(
            [(i["kind"], i["line"], i["column_index"]) for i in report["issues"]],
            [("high_null", 1, 2)],
        )


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            issues_of(report, "ragged_row"),
            [
                {"kind": "ragged_row", "line": 3, "column_index": None, "column": None,
                 "message": "expected 3 fields, found 2"},
                {"kind": "ragged_row", "line": 4, "column_index": None, "column": None,
                 "message": "expected 3 fields, found 4"},
            ],
        )
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id, name,id,name\n1,a,2,b\n")
        self.assertEqual(
            [(i["line"], i["column_index"], i["message"]) for i in issues_of(report, "duplicate_header")],
            [(1, 3, "header 'id' repeats column 1"), (1, 4, "header 'name' repeats column 2")],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id", "name"])

    def test_high_null_threshold(self) -> None:
        text = "a,b\n1,\n2,\n3,x\n"
        self.assertEqual([i["column"] for i in issues_of(profile_csv(text), "high_null")], ["b"])
        self.assertEqual(issues_of(profile_csv(text, null_threshold=0.7), "high_null"), [])

    def test_line_numbers_follow_blank_lines_and_multiline_fields(self) -> None:
        text = '\nx,y\n1,"two\nlines"\n\nbad,3\n4\n'
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            [(i["kind"], i["line"]) for i in report["issues"]],
            [("type_drift", 6), ("ragged_row", 7)],
        )


class TestDialectAndInputs(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            with self.subTest(text=text):
                self.assertEqual(
                    profile_csv(text),
                    {"dialect": {"delimiter": ","}, "header_line": None, "row_count": 0,
                     "columns": [], "issues": []},
                )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["issues"], [])

    def test_sniffs_semicolon_and_honours_explicit_delimiter(self) -> None:
        text = "a;b\n1;2\n3;4\n"
        self.assertEqual(profile_csv(text)["dialect"]["delimiter"], ";")
        report = profile_csv(text, delimiter=",")
        self.assertEqual([c["name"] for c in report["columns"]], ["a;b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "n,d,n\n1,2024-01-01,x\nz,,y,extra\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        self.assertEqual(json.loads(first), profile_csv(text))


if __name__ == "__main__":
    unittest.main()
