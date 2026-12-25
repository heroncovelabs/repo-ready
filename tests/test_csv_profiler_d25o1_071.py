import json
import unittest

from repo_ready.csv_profiler_d25o1_071 import profile_csv

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
NO_ANOMALIES = {"ragged_rows": [], "duplicate_headers": [], "high_null_columns": [], "type_drift": []}


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        report = profile_csv(
            "id,score,active,joined,name\n"
            "1,2.5,true,2024-01-31,ann\n"
            "2,3,False,2023-12-01,bob\n"
            "3,-1.0,true,2024-02-29,ann\n"
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "score", "active", "joined", "name"])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])
        self.assertEqual(
            [c["type"] for c in report["columns"]], ["int", "float", "bool", "iso_date", "string"]
        )
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        self.assertEqual((column(report, "score")["min"], column(report, "score")["max"]), (-1.0, 3.0))
        self.assertEqual((column(report, "active")["min"], column(report, "active")["max"]), (False, True))
        joined = column(report, "joined")
        self.assertEqual((joined["min"], joined["max"]), ("2023-12-01", "2024-02-29"))
        name = column(report, "name")
        self.assertEqual(name["distinct_count"], 2)
        self.assertEqual((name["min"], name["max"]), ("ann", "bob"))
        self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_invalid_iso_date_is_string(self) -> None:
        report = profile_csv("d\n2024-02-30\n2024-13-01\n")
        self.assertEqual(column(report, "d")["type"], "string")
        report = profile_csv("d\n2024-02-28\n")
        self.assertEqual(column(report, "d")["type"], "iso_date")

    def test_mixed_types_report_type_drift_lines(self) -> None:
        report = profile_csv("qty,when\n1,2024-01-01\n2,2024-01-02\nmany,soon\n4,2024-01-04\n")
        self.assertEqual(column(report, "qty")["type"], "int")
        self.assertEqual(column(report, "qty")["type_counts"], {"int": 3, "string": 1})
        self.assertEqual((column(report, "qty")["min"], column(report, "qty")["max"]), (1, 4))
        drift = report["anomalies"]["type_drift"]
        self.assertEqual(
            [(d["line"], d["column"], d["value"], d["expected"], d["actual"]) for d in drift],
            [(4, "qty", "many", "int", "string"), (4, "when", "soon", "iso_date", "string")],
        )

    def test_int_counts_as_float_and_string_column_accepts_all(self) -> None:
        report = profile_csv("x,label\n1,a\n2.5,b\n3,7\n")
        self.assertEqual(column(report, "x")["type"], "float")
        self.assertEqual(column(report, "label")["type"], "string")
        self.assertEqual(column(report, "label")["max"], "b")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_null_rates_and_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,NULL\n3,n/a\n,7\n")
        self.assertEqual(column(report, "a")["null_count"], 1)
        self.assertEqual(column(report, "a")["null_rate"], 0.25)
        self.assertEqual(column(report, "b")["null_rate"], 0.75)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "column_index": 2, "null_rate": 0.75}],
        )
        strict = profile_csv("a,b\n1,\n2,NULL\n3,n/a\n,7\n", high_null_threshold=0.2)
        self.assertEqual([c["column"] for c in strict["anomalies"]["high_null_columns"]], ["a", "b"])

    def test_ragged_rows_with_line_numbers(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n")
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}, {"line": 5, "expected": 3, "actual": 4}],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_multiline_quoted_field_keeps_start_lines(self) -> None:
        report = profile_csv('note,n\n"line one\nline two",1\nok,2\nbad,x\n')
        self.assertEqual(report["row_count"], 3)
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["value"]) for d in drift], [(5, "x")])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,3\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 2, "columns": [1, 3]},
                {"name": "name", "line": 2, "columns": [2, 4]},
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "  \n"):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertIsNone(column(report, "a")["min"])
        self.assertEqual(report["anomalies"], NO_ANOMALIES)

    def test_dialect_detection(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["delimiter"], ",")
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter="|")["columns"][1]["max"], 2)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = BOM + "id,v,d\n1,x,2024-01-01\n2,,bad\n3,4\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        self.assertEqual(json.loads(first)["columns"][0]["name"], "id")

    def test_rejects_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
