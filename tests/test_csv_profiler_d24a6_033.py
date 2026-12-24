import json
import unittest

from repo_ready.csv_profiler_d24a6_033 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


def kinds(report: dict, kind: str) -> list[dict]:
    return [a for a in report["anomalies"] if a["kind"] == kind]


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_types_bounds_and_counts(self) -> None:
        text = (
            "id,price,active,when,label\n"
            "1,2.5,true,2024-01-31,b\n"
            "2,3,false,2023-12-01,a\n"
            "3,,TRUE,2024-02-29,a\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [c["type"] for c in report["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        price = column(report, "price")
        self.assertEqual((price["min"], price["max"]), (2.5, 3.0))
        self.assertEqual(price["null_count"], 1)
        self.assertEqual(price["null_rate"], 0.333333)
        active = column(report, "active")
        self.assertEqual((active["min"], active["max"]), (False, True))
        when = column(report, "when")
        self.assertEqual((when["min"], when["max"]), ("2023-12-01", "2024-02-29"))
        label = column(report, "label")
        self.assertEqual(label["distinct_count"], 2)
        self.assertEqual((label["min"], label["max"]), ("a", "b"))
        self.assertEqual(report["anomalies"], [])

    def test_invalid_iso_date_is_string(self) -> None:
        report = profile_csv("d\n2023-02-29\n2023-13-01\n")
        self.assertEqual(column(report, "d")["type"], "string")

    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "n,x\n1,a\n2,b\n\noops,c\n4,d\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(
            kinds(report, "type_drift"),
            [{"kind": "type_drift", "line": 5, "column": 0, "name": "n",
              "expected": "int", "actual": "string", "value": "oops"}],
        )
        self.assertEqual((column(report, "n")["min"], column(report, "n")["max"]), (1, 4))

    def test_ints_widen_to_float(self) -> None:
        report = profile_csv("v\n1\n2.5\n-3\n")
        self.assertEqual(column(report, "v")["type"], "float")
        self.assertEqual((column(report, "v")["min"], column(report, "v")["max"]), (-3.0, 2.5))
        self.assertEqual(kinds(report, "type_drift"), [])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            [(a["line"], a["expected"], a["actual"]) for a in kinds(report, "ragged_row")],
            [(3, 3, 2), (4, 3, 4)],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_multiline_quoted_field_reports_start_line(self) -> None:
        text = 'a,b\n"x\ny",1\nz\n'
        report = profile_csv(text)
        self.assertEqual([a["line"] for a in kinds(report, "ragged_row")], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id\n1,x,2\n")
        self.assertEqual(report["dialect"]["header_line"], 2)
        self.assertEqual(
            kinds(report, "duplicate_header"),
            [{"kind": "duplicate_header", "line": 2, "column": 0, "name": "id", "columns": [0, 2]}],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_high_null_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,NULL\n3,x\n", null_threshold=0.5)
        [anomaly] = kinds(report, "high_null_column")
        self.assertEqual(anomaly["column"], 1)
        self.assertEqual(anomaly["line"], 1)
        self.assertEqual(anomaly["null_rate"], 0.666667)
        self.assertEqual(anomaly["null_lines"], [2, 3])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
        header_only = profile_csv("a,b\n")
        self.assertEqual(header_only["row_count"], 0)
        self.assertEqual(
            [(c["type"], c["null_rate"], c["min"]) for c in header_only["columns"]],
            [("string", 0.0, None), ("string", 0.0, None)],
        )

    def test_delimiter_sniffing(self) -> None:
        report = profile_csv("a;b;c\n1;2;3\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(len(report["columns"]), 3)
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv("solo\n1\n")["dialect"]["delimiter"], ",")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "a,a,b\n1,x\nfoo,y,2024-01-01\n2,,\n"
        first = json.dumps(profile_csv(text), sort_keys=True, allow_nan=False)
        second = json.dumps(profile_csv(text), sort_keys=True, allow_nan=False)
        self.assertEqual(first, second)
        lines = [a["line"] for a in profile_csv(text)["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
