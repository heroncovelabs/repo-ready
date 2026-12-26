import json
import unittest

from repo_ready.csv_profiler_d26o7c_090 import profile_csv


def _kinds(report: dict, kind: str) -> list[dict]:
    return [a for a in report["anomalies"] if a["kind"] == kind]


class TestTypeInference(unittest.TestCase):
    def test_basic_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "3,1.5,true,2024-02-29,bob\n"
            "1,2,False,2023-12-31,alice\n"
            "2,-0.5,TRUE,2024-01-15,carol\n"
        )
        report = profile_csv(text)
        columns = report["columns"]
        self.assertEqual([c["name"] for c in columns], ["id", "price", "active", "joined", "name"])
        self.assertEqual([c["index"] for c in columns], [0, 1, 2, 3, 4])
        self.assertEqual(
            [c["type"] for c in columns], ["int", "float", "bool", "iso_date", "string"]
        )
        self.assertEqual((columns[0]["min"], columns[0]["max"]), (1, 3))
        self.assertEqual((columns[1]["min"], columns[1]["max"]), (-0.5, 2.0))
        self.assertEqual((columns[2]["min"], columns[2]["max"]), (False, True))
        self.assertEqual((columns[3]["min"], columns[3]["max"]), ("2023-12-31", "2024-02-29"))
        self.assertEqual((columns[4]["min"], columns[4]["max"]), ("alice", "carol"))
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["anomalies"], [])

    def test_mixed_types_report_drift_with_line_numbers(self) -> None:
        text = "a,b\n1,x\n2,y\nthree,z\n4,5\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual(report["columns"][1]["type"], "string")
        self.assertEqual(
            _kinds(report, "type_drift"),
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "index": 0,
                    "column": "a",
                    "expected": "int",
                    "actual": "string",
                    "value": "three",
                },
                {
                    "kind": "type_drift",
                    "line": 5,
                    "index": 1,
                    "column": "b",
                    "expected": "string",
                    "actual": "int",
                    "value": "5",
                },
            ],
        )
        self.assertEqual((report["columns"][0]["min"], report["columns"][0]["max"]), (1, 4))

    def test_int_and_float_mix_is_float_without_drift(self) -> None:
        report = profile_csv("v\n1\n2.5\n3\n")
        self.assertEqual(report["columns"][0]["type"], "float")
        self.assertEqual(report["columns"][0]["max"], 3.0)
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates_are_validated(self) -> None:
        report = profile_csv("d\n2024-01-01\n2024-02-30\n2024-03-05\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2024-01-01", "2024-03-05"))
        drift = _kinds(report, "type_drift")
        self.assertEqual([(a["line"], a["actual"]) for a in drift], [(3, "string")])

    def test_nulls_and_distinct_counts(self) -> None:
        text = "a,b\n1,\nNULL,x\n1,n/a\n,x\n"
        report = profile_csv(text)
        a, b = report["columns"]
        self.assertEqual((a["null_rate"], a["distinct_count"]), (0.5, 1))
        self.assertEqual((b["null_rate"], b["distinct_count"]), (0.5, 1))
        self.assertEqual(_kinds(report, "high_null"), [])

    def test_all_null_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        b = report["columns"][1]
        self.assertEqual((b["type"], b["min"], b["max"], b["null_rate"]), (None, None, None, 1.0))
        self.assertEqual(
            _kinds(report, "high_null"),
            [{"kind": "high_null", "index": 1, "column": "b", "null_rate": 1.0}],
        )


class TestAnomalies(unittest.TestCase):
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
        self.assertEqual(report["columns"][2]["null_rate"], round(1 / 3, 6))

    def test_multiline_field_keeps_start_line(self) -> None:
        text = 'a,b\n1,"multi\nline"\nx,ok\n'
        report = profile_csv(text)
        drift = _kinds(report, "type_drift")
        self.assertEqual([(a["line"], a["value"]) for a in drift], [(4, "x")])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            _kinds(report, "duplicate_header"),
            [
                {"kind": "duplicate_header", "line": 2, "index": 0, "column": "id", "indexes": [0, 2]},
                {
                    "kind": "duplicate_header",
                    "line": 2,
                    "index": 1,
                    "column": "name",
                    "indexes": [1, 3],
                },
            ],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id", "name", "x"])

    def test_high_null_threshold(self) -> None:
        text = "a,b\n1,\n2,\n3,x\n"
        self.assertEqual(len(_kinds(profile_csv(text), "high_null")), 1)
        self.assertEqual(_kinds(profile_csv(text, null_threshold=0.7), "high_null"), [])


class TestDialectAndReport(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual([c["type"] for c in report["columns"]], [None, None])

    def test_delimiter_sniffing(self) -> None:
        self.assertEqual(profile_csv('"x,y";b\n1;2\n')["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["delimiter"], ",")
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "b,a,b\n1,2024-01-01,true\nx,,\n1,2\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        lines = [a.get("line", 0) for a in json.loads(first)["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
