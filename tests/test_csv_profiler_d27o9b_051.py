import json
import unittest

from repo_ready.csv_profiler_d27o9b_051 import classify_value, profile_csv, profile_csv_json


def anomalies_of(report: dict, kind: str) -> list[dict]:
    return [anomaly for anomaly in report["anomalies"] if anomaly["kind"] == kind]


class ClassifyValueTestCase(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-3.5e2"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("nan"), "string")
        self.assertEqual(classify_value("hello"), "string")


class ProfileCsvTestCase(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertIsNone(report["columns"][0]["min"])
        self.assertEqual(report["anomalies"], [])

    def test_mixed_types_and_bounds(self) -> None:
        text = "id,score,active,label\n1,2.5,true,b\n2,3,false,a\n3,,TRUE,c\n"
        report = profile_csv(text)
        id_col, score, active, label = report["columns"]
        self.assertEqual((id_col["type"], id_col["min"], id_col["max"]), ("int", 1, 3))
        self.assertEqual((score["type"], score["min"], score["max"]), ("float", 2.5, 3.0))
        self.assertEqual(score["null_count"], 1)
        self.assertEqual(score["null_rate"], 0.3333)
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        self.assertEqual(active["distinct_count"], 3)
        self.assertEqual((label["type"], label["min"], label["max"]), ("string", "a", "c"))
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("when\n2024-03-01\n2023-12-31\n2024-03-01\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual(column["min"], "2023-12-31")
        self.assertEqual(column["max"], "2024-03-01")
        self.assertEqual(column["distinct_count"], 2)

    def test_type_drift_line_numbers(self) -> None:
        text = "n,d\n1,2024-01-01\n2,2024-01-02\noops,2024-01-03\n4,not-a-date\n"
        report = profile_csv(text)
        drift = anomalies_of(report, "type_drift")
        self.assertEqual([(a["line"], a["column"]) for a in drift], [(4, "n"), (5, "d")])
        self.assertEqual(report["columns"][0]["min"], 1)
        self.assertEqual(report["columns"][0]["max"], 4)

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = anomalies_of(report, "ragged_row")
        self.assertEqual([a["line"] for a in ragged], [3, 5])
        self.assertEqual(ragged[0]["message"], "expected 3 fields, found 2")
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_multiline_record_reports_start_line(self) -> None:
        text = 'a,b\n1,"two\nlines"\n2\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual([a["line"] for a in anomalies_of(report, "ragged_row")], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id\n1,x,2\n")
        duplicates = anomalies_of(report, "duplicate_header")
        self.assertEqual(len(duplicates), 1)
        self.assertEqual(duplicates[0]["line"], 1)
        self.assertEqual(duplicates[0]["column"], "id")
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])
        self.assertEqual(report["columns"][2]["min"], 2)

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,n/a\n4,x\n"
        report = profile_csv(text)
        high_null = anomalies_of(report, "high_null")
        self.assertEqual([(a["column"], a["line"]) for a in high_null], [("b", 1)])
        self.assertEqual(report["columns"][1]["null_rate"], 0.75)
        self.assertEqual(anomalies_of(profile_csv(text, null_threshold=0.8), "high_null"), [])

    def test_dialect_sniffing_and_override(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(len(report["columns"]), 2)
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report["dialect"]["delimiter"], "|")

    def test_deterministic_json(self) -> None:
        text = "x,y,x\n1,a\n2,b,3,4\nz,,\n"
        first = profile_csv_json(text)
        self.assertEqual(first, profile_csv_json(text))
        report = json.loads(first)
        self.assertEqual(report, profile_csv(text))
        keys = [(a["line"], a["kind"]) for a in report["anomalies"]]
        self.assertEqual(keys, sorted(keys, key=lambda item: item[0]))
        self.assertEqual([c["name"] for c in report["columns"]], ["x", "y", "x"])


if __name__ == "__main__":
    unittest.main()
