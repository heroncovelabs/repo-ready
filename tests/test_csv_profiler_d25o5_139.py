import json
import unittest

from repo_ready.csv_profiler_d25o5_139 import classify_value, profile_csv


def _column(report, name):
    return next(col for col in report["columns"] if col["name"] == name)


def _anomalies(report, kind):
    return [a for a in report["anomalies"] if a["kind"] == kind]


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        cases = {
            "": "null",
            " NA ": "null",
            "null": "null",
            "True": "bool",
            "false": "bool",
            "-42": "int",
            "3.5": "float",
            "1e3": "float",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "20240101": "int",
            "nan": "string",
            "hello": "string",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(classify_value(value), expected)


class TestProfileCsv(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            with self.subTest(text=text):
                self.assertEqual(
                    profile_csv(text),
                    {
                        "dialect": {"delimiter": ","},
                        "header_line": None,
                        "row_count": 0,
                        "columns": [],
                        "anomalies": [],
                    },
                )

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
        self.assertEqual(report["anomalies"], [])

    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,day,name\n"
            "3,1.5,true,2024-01-10,bob\n"
            "1,2,false,2023-12-31,alice\n"
            "2,,TRUE,2024-03-01,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "day", "name"])
        self.assertEqual(
            [c["type"] for c in report["columns"]], ["int", "float", "bool", "iso_date", "string"]
        )
        ids = _column(report, "id")
        self.assertEqual((ids["min"], ids["max"], ids["distinct_count"]), (1, 3, 3))
        price = _column(report, "price")
        self.assertEqual((price["min"], price["max"]), (1.5, 2.0))
        self.assertEqual((price["null_count"], price["null_rate"]), (1, 0.3333))
        active = _column(report, "active")
        self.assertEqual((active["min"], active["max"]), (False, True))
        day = _column(report, "day")
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-03-01"))
        name = _column(report, "name")
        self.assertEqual((name["min"], name["max"], name["distinct_count"]), ("alice", "bob", 2))
        self.assertEqual(report["anomalies"], [])

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "v\n1\n2.5\noops\n4\n2024-01-01\n"
        report = profile_csv(text, delimiter=",")
        self.assertEqual(_column(report, "v")["type"], "string")
        self.assertEqual(
            _anomalies(report, "type_drift"),
            [
                {"kind": "type_drift", "line": 4, "column": "v", "index": 0,
                 "expected": "numeric", "actual": "string", "value": "oops"},
                {"kind": "type_drift", "line": 6, "column": "v", "index": 0,
                 "expected": "numeric", "actual": "iso_date", "value": "2024-01-01"},
            ],
        )

    def test_ints_and_floats_do_not_drift(self) -> None:
        report = profile_csv("x,y\n1,a\n2.5,b\n")
        self.assertEqual(_column(report, "x")["type"], "float")
        self.assertEqual(report["anomalies"], [])

    def test_ragged_rows_with_blank_lines_and_multiline_fields(self) -> None:
        text = 'a,b,c\n1,2,3\n\n4,5\n"multi\nline",7,8,9\n10,11,12\n'
        report = profile_csv(text)
        self.assertEqual(
            _anomalies(report, "ragged_row"),
            [
                {"kind": "ragged_row", "line": 4, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,3\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            _anomalies(report, "duplicate_header"),
            [
                {"kind": "duplicate_header", "line": 2, "column": "id", "indexes": [0, 2]},
                {"kind": "duplicate_header", "line": 2, "column": "name", "indexes": [1, 3]},
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,null\n3,x\n", max_null_rate=0.5)
        self.assertEqual(
            _anomalies(report, "high_null_column"),
            [{"kind": "high_null_column", "line": None, "column": "b", "index": 1, "null_rate": 0.6667}],
        )

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual(_column(report, "a")["type"], "int")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "a,a,b\n1,x,2024-01-01\n2,,\nz,y\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        lines = [a["line"] for a in profile_csv(text)["anomalies"]]
        self.assertEqual(lines, [1, 4, 4, None])


if __name__ == "__main__":
    unittest.main()
