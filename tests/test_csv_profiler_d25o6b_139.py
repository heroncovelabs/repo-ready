import json
import unittest

from repo_ready.csv_profiler_d25o6b_139 import profile_csv


def _kinds(report: dict, kind: str) -> list[dict]:
    return [a for a in report["anomalies"] if a["kind"] == kind]


class TestTypeInference(unittest.TestCase):
    def test_column_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "3,1.5,true,2024-01-31,bob\n"
            "1,2,FALSE,2023-12-01,alice\n"
            "2,-0.25,true,2024-02-29,carol\n"
        )
        columns = profile_csv(text)["columns"]
        self.assertEqual([c["name"] for c in columns], ["id", "price", "active", "joined", "name"])
        self.assertEqual(
            [c["type"] for c in columns], ["int", "float", "bool", "iso_date", "string"]
        )
        self.assertEqual([(c["min"], c["max"]) for c in columns], [
            (1, 3),
            (-0.25, 2.0),
            (False, True),
            ("2023-12-01", "2024-02-29"),
            ("alice", "carol"),
        ])
        self.assertEqual([c["distinct_count"] for c in columns], [3, 3, 2, 3, 3])

    def test_mixed_types_report_drift_with_line_numbers(self) -> None:
        text = "a,b\n1,x\n2,y\noops,z\n4,5\n"
        report = profile_csv(text)
        a, b = report["columns"]
        self.assertEqual((a["type"], a["min"], a["max"]), ("int", 1, 4))
        self.assertEqual(b["type"], "string")
        self.assertEqual(
            _kinds(report, "type_drift"),
            [
                {"kind": "type_drift", "line": 4, "column": "a", "index": 0,
                 "expected": "int", "actual": "string", "value": "oops"},
                {"kind": "type_drift", "line": 5, "column": "b", "index": 1,
                 "expected": "string", "actual": "int", "value": "5"},
            ],
        )

    def test_int_and_float_mix_is_float(self) -> None:
        column = profile_csv("x\n1\n2.5\n3\n")["columns"][0]
        self.assertEqual((column["type"], column["min"], column["max"]), ("float", 1.0, 3.0))

    def test_iso_dates_reject_invalid_calendar_days(self) -> None:
        report = profile_csv("d\n2024-02-29\n2023-02-29\n2024-03-01\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2024-02-29", "2024-03-01"))
        self.assertEqual(
            [(a["line"], a["actual"]) for a in _kinds(report, "type_drift")], [(3, "string")]
        )

    def test_null_rates_and_high_null(self) -> None:
        report = profile_csv("a,b\n1,\n2,NULL\n,n/a\n4,x\n", null_threshold=0.5)
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"]), (1, 0.25))
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(
            _kinds(report, "high_null"),
            [{"kind": "high_null", "column": "b", "index": 1, "null_rate": 0.75}],
        )


class TestStructure(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            _kinds(report, "ragged_row"),
            [
                {"kind": "ragged_row", "line": 3, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_multiline_quoted_field_keeps_start_line(self) -> None:
        text = 'a,b\n1,"two\nlines"\n3\n'
        self.assertEqual([a["line"] for a in _kinds(profile_csv(text), "ragged_row")], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            _kinds(report, "duplicate_header"),
            [
                {"kind": "duplicate_header", "line": 2, "column": "id", "indices": [0, 2]},
                {"kind": "duplicate_header", "line": 2, "column": "name", "indices": [1, 3]},
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])

    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["header_line"], None)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            report["columns"][0],
            {"index": 0, "name": "a", "type": "string", "null_count": 0, "null_rate": 0.0,
             "distinct_count": 0, "min": None, "max": None},
        )
        self.assertEqual(report["anomalies"], [])

    def test_delimiter_sniffing(self) -> None:
        report = profile_csv("a;b\n1;2\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])
        self.assertEqual(profile_csv("a\tb|c\n1\t2\n")["dialect"], {"delimiter": "\t"})

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "a,a,b\n1,2\n2,x,\n,3,2024-01-01\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        self.assertEqual(
            [(a["kind"], a.get("line")) for a in profile_csv(text)["anomalies"]],
            [("duplicate_header", 1), ("ragged_row", 2), ("type_drift", 3),
             ("high_null", None)],
        )


if __name__ == "__main__":
    unittest.main()
