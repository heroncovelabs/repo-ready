import json
import unittest

from repo_ready.csv_profiler_d24e1_321 import classify_value, profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


def anomalies_of(report: dict, kind: str) -> list[dict]:
    return [a for a in report["anomalies"] if a["kind"] == kind]


class ClassifyValueTest(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(classify_value("-12"), "int")
        self.assertEqual(classify_value("3.5"), "float")
        self.assertEqual(classify_value("1e3"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("nan"), "string")
        self.assertEqual(classify_value("1e999"), "string")
        self.assertEqual(classify_value("hello"), "string")

    def test_null_tokens(self) -> None:
        for token in ("", "NULL", "na", "N/A"):
            self.assertIsNone(classify_value(token))


class ProfileCsvTest(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,score,active,joined,name\n"
            "1,2.5,true,2024-01-15,Ann\n"
            "2,3,false,2023-12-31,Bob\n"
            "3,,TRUE,2024-03-01,Ann\n"
        )
        report = profile_csv(text)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "score", "active", "joined", "name"])
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4, 5])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])

        self.assertEqual(column(report, "id"), {
            "position": 1, "name": "id", "type": "int", "null_count": 0,
            "null_rate": 0.0, "distinct_count": 3, "min": 1, "max": 3,
        })
        score = column(report, "score")
        self.assertEqual((score["type"], score["min"], score["max"]), ("float", 2.5, 3.0))
        self.assertEqual((score["null_count"], score["null_rate"]), (1, 0.333333))
        active = column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        name = column(report, "name")
        self.assertEqual((name["type"], name["distinct_count"], name["min"], name["max"]), ("string", 2, "Ann", "Bob"))

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-05-01\n2023-11-30\n2024-02-29\n")
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-11-30", "2024-05-01"))

    def test_mixed_types_report_type_drift(self) -> None:
        text = "qty,flag\n1,true\n2,false\nabc,true\n4,2024-01-01\n"
        report = profile_csv(text)
        qty = column(report, "qty")
        self.assertEqual((qty["type"], qty["min"], qty["max"]), ("int", 1, 4))
        self.assertEqual(anomalies_of(report, "type_drift"), [
            {"kind": "type_drift", "line": 4, "position": 1, "column": "qty",
             "expected": "int", "actual": "string", "value": "abc"},
            {"kind": "type_drift", "line": 5, "position": 2, "column": "flag",
             "expected": "bool", "actual": "iso_date", "value": "2024-01-01"},
        ])

    def test_ragged_rows_use_physical_line_numbers(self) -> None:
        text = 'a,b\n\n1,2\n"multi\nline",2,3\n4\n'
        report = profile_csv(text)
        self.assertEqual(anomalies_of(report, "ragged_row"), [
            {"kind": "ragged_row", "line": 4, "expected": 2, "actual": 3},
            {"kind": "ragged_row", "line": 6, "expected": 2, "actual": 1},
        ])
        self.assertEqual(column(report, "b")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(anomalies_of(report, "duplicate_header"), [
            {"kind": "duplicate_header", "line": 2, "position": 1, "column": "id", "positions": [1, 3]},
            {"kind": "duplicate_header", "line": 2, "position": 2, "column": "name", "positions": [2, 4]},
        ])
        self.assertEqual(len(report["columns"]), 5)

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(anomalies_of(report, "high_null"), [
            {"kind": "high_null", "line": None, "position": 2, "column": "b", "null_rate": 0.666667},
        ])
        self.assertEqual(anomalies_of(profile_csv(text, high_null_threshold=0.7), "high_null"), [])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(column(report, "a")["type"], "string")
        self.assertEqual(report["anomalies"], [])

    def test_delimiter_detection(self) -> None:
        report = profile_csv("a;b\r\n1;x\r\n2;y\r\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(column(report, "a")["max"], 2)
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter=",")["columns"][0]["name"], "a|b")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "x,x\n1,a\n2\nfoo,b,c\n,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        lines = [a["line"] for a in profile_csv(text)["anomalies"]]
        self.assertEqual(lines, sorted(lines, key=lambda line: (line is None, line or 0)))


if __name__ == "__main__":
    unittest.main()
