import json
import unittest

from repo_ready.csv_profiler_d25o2_127 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(item for item in report["columns"] if item["name"] == name)


def kinds(report: dict, kind: str) -> list[dict]:
    return [item for item in report["anomalies"] if item["kind"] == kind]


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_types_nulls_distinct_and_bounds(self) -> None:
        text = (
            "id,score,active,joined,name\n"
            "1,2.5,true,2024-01-31,ann\n"
            "2,3,false,2023-12-01,bob\n"
            "3,,TRUE,2024-02-29,ann\n"
            "4,-1e2,false,NA,\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["dialect"], {"delimiter": ","})
        self.assertEqual([item["name"] for item in report["columns"]], ["id", "score", "active", "joined", "name"])
        self.assertEqual(
            column(report, "id"),
            {
                "index": 0,
                "name": "id",
                "type": "int",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 4,
                "min": 1,
                "max": 4,
            },
        )
        score = column(report, "score")
        self.assertEqual((score["type"], score["min"], score["max"]), ("float", -100.0, 3.0))
        self.assertEqual((score["null_count"], score["null_rate"]), (1, 0.25))
        active = column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"], active["distinct_count"]), ("bool", False, True, 3))
        name = column(report, "name")
        self.assertEqual((name["type"], name["distinct_count"], name["min"], name["max"]), ("string", 2, "ann", "bob"))
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-11-15\n2024-02-30\n2024-12-31\n")
        day = column(report, "day")
        self.assertEqual((day["type"], day["min"], day["max"]), ("iso_date", "2023-11-15", "2024-12-31"))
        self.assertEqual(
            kinds(report, "type_drift"),
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "column": "day",
                    "index": 0,
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "2024-02-30",
                }
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,label\n1,a\n2,b\n\noops,c\n4,7\n5,d\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "qty")["type"], "int")
        self.assertEqual(column(report, "label")["type"], "string")
        drift = kinds(report, "type_drift")
        self.assertEqual([(item["line"], item["column"], item["actual"]) for item in drift], [(5, "qty", "string")])

    def test_tied_mixed_column_falls_back_to_string(self) -> None:
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(column(report, "v")["type"], "string")
        self.assertEqual(kinds(report, "type_drift"), [])

    def test_ragged_rows(self) -> None:
        text = 'a,b,c\n1,2,3\n4,5\n"multi\nline",8,9,10\n7,8,9\n'
        report = profile_csv(text, delimiter=",")
        self.assertEqual(
            kinds(report, "ragged_row"),
            [
                {"kind": "ragged_row", "line": 3, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            kinds(report, "duplicate_header"),
            [
                {"kind": "duplicate_header", "line": 2, "column": "id", "indexes": [0, 2]},
                {"kind": "duplicate_header", "line": 2, "column": "name", "indexes": [1, 3]},
            ],
        )
        self.assertEqual([item["index"] for item in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,null\n3,x\n", null_threshold=0.6)
        self.assertEqual(
            kinds(report, "high_null"),
            [{"kind": "high_null", "column": "b", "index": 1, "null_rate": 0.666667}],
        )
        self.assertEqual(report["anomalies"][-1]["kind"], "high_null")

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual((report["row_count"], report["columns"], report["anomalies"]), (0, [], []))
            self.assertIsNone(report["header_line"])
        header_only = profile_csv("a,b\n")
        self.assertEqual(header_only["row_count"], 0)
        self.assertEqual([(item["type"], item["null_rate"], item["min"]) for item in header_only["columns"]], [(None, 0.0, None)] * 2)
        self.assertEqual(header_only["anomalies"], [])

    def test_detects_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(column(report, "a")["type"], "int")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,id,when\n1,2,2024-01-01\nx,3\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        lines = [item.get("line") for item in json.loads(first)["anomalies"]]
        self.assertEqual(lines, sorted(lines, key=lambda line: (line is None, line or 0)))

    def test_rejects_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
