import json
import unittest

from repo_ready.csv_profiler_d25o4_178 import classify_value, profile_csv


def _kinds(report: dict, kind: str) -> list[dict]:
    return [item for item in report["anomalies"] if item["kind"] == kind]


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        cases = {
            "": "null",
            " NULL ": "null",
            "n/a": "null",
            "True": "bool",
            "no": "bool",
            "-42": "int",
            "3.5": "float",
            "1e3": "float",
            ".5": "float",
            "1e999": "string",
            "nan": "string",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "2024-01-01T10:00": "string",
            "hello": "string",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(classify_value(value), expected)


class TestProfileCsv(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n  \n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["column_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertIsNone(report["columns"][0]["min"])
        self.assertEqual(report["anomalies"], [])

    def test_column_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "3,1.5,true,2024-03-01,bob\n"
            "1,2,false,2023-12-31,alice\n"
            "2,10.25,yes,2024-01-15,bob\n"
        )
        report = profile_csv(text)
        columns = {c["name"]: c for c in report["columns"]}
        self.assertEqual(
            [c["type"] for c in report["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual((columns["id"]["min"], columns["id"]["max"]), (1, 3))
        self.assertEqual((columns["price"]["min"], columns["price"]["max"]), (1.5, 10.25))
        self.assertIsInstance(columns["price"]["min"], float)
        self.assertEqual((columns["active"]["min"], columns["active"]["max"]), (False, True))
        self.assertEqual(
            (columns["joined"]["min"], columns["joined"]["max"]),
            ("2023-12-31", "2024-03-01"),
        )
        self.assertEqual(columns["name"]["distinct_count"], 2)
        self.assertEqual(columns["name"]["min"], "alice")
        self.assertEqual(report["anomalies"], [])

    def test_mixed_types_report_type_drift(self) -> None:
        text = "qty,code\n1,a\n2,7\noops,b\n4,true\n"
        report = profile_csv(text)
        qty, code = report["columns"]
        self.assertEqual(qty["type"], "int")
        self.assertEqual((qty["min"], qty["max"]), (1, 4))
        self.assertEqual(code["type"], "string")
        self.assertEqual(
            _kinds(report, "type_drift"),
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "column": 1,
                    "name": "qty",
                    "expected": "int",
                    "found": "string",
                    "value": "oops",
                }
            ],
        )

    def test_tied_kinds_fall_back_to_string(self) -> None:
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["anomalies"], [])

    def test_iso_date_drift(self) -> None:
        text = "day\n2024-01-01\n2024-02-30\n2024-03-01\n"
        report = profile_csv(text)
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2024-01-01", "2024-03-01"))
        drift = _kinds(report, "type_drift")
        self.assertEqual([(d["line"], d["value"]) for d in drift], [(3, "2024-02-30")])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = _kinds(report, "ragged_row")
        self.assertEqual(
            [(r["line"], r["expected"], r["found"]) for r in ragged],
            [(3, 3, 2), (5, 3, 4)],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        text = "\nid, name ,id,name\n1,a,2,b\n"
        report = profile_csv(text)
        duplicates = _kinds(report, "duplicate_header")
        self.assertEqual(
            [(d["line"], d["column"], d["name"], d["first_column"]) for d in duplicates],
            [(2, 3, "id", 1), (2, 4, "name", 2)],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][1]["null_rate"], 0.666667)
        high = _kinds(report, "high_null")
        self.assertEqual(len(high), 1)
        self.assertEqual((high[0]["column"], high[0]["lines"]), (2, [2, 3]))
        self.assertEqual(_kinds(profile_csv(text, null_threshold=0.9), "high_null"), [])

    def test_multiline_field_line_numbers(self) -> None:
        text = 'n,note\n1,"two\nlines"\n2,a\nx,ok\n'
        report = profile_csv(text)
        drift = _kinds(report, "type_drift")
        self.assertEqual([d["line"] for d in drift], [5])

    def test_delimiter_detection(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["delimiter"], ",")
        report = profile_csv("a;b\n1;2\n", delimiter=",")
        self.assertEqual(report["column_count"], 1)

    def test_anomalies_sorted_and_report_deterministic(self) -> None:
        text = "x,x\n1\n,\nfoo,2\n3,4\n"
        report = profile_csv(text)
        self.assertEqual(
            [(a["kind"], a["line"]) for a in report["anomalies"]],
            [
                ("duplicate_header", 1),
                ("ragged_row", 2),
                ("type_drift", 4),
                ("high_null", None),
            ],
        )
        encoded = json.dumps(report, sort_keys=True, allow_nan=False)
        self.assertEqual(encoded, json.dumps(profile_csv(text), sort_keys=True))
        self.assertEqual(json.loads(encoded), report)


if __name__ == "__main__":
    unittest.main()
