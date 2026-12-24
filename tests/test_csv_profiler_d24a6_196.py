import json
import unittest

from repo_ready.csv_profiler_d24a6_196 import classify_value, profile_csv


def _column(report, name):
    return next(column for column in report["columns"] if column["name"] == name)


def _kinds(report, kind):
    return [anomaly for anomaly in report["anomalies"] if anomaly["kind"] == kind]


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(classify_value("-12"), "int")
        self.assertEqual(classify_value("3.5e2"), "float")
        self.assertEqual(classify_value("True"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("inf"), "string")
        self.assertIsNone(classify_value(""))
        self.assertIsNone(classify_value("N/A"))


class TestProfileCsv(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = "id,score,active,label\n1,2.5,true,a\n2,3,false,b\n3,-1.25,yes,a\n"
        report = profile_csv(text)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "score", "active", "label"])
        self.assertEqual(
            [c["type"] for c in report["columns"]], ["int", "float", "bool", "string"]
        )
        self.assertEqual(_column(report, "id")["min"], 1)
        self.assertEqual(_column(report, "id")["max"], 3)
        self.assertEqual(_column(report, "score")["min"], -1.25)
        self.assertEqual(_column(report, "score")["max"], 3.0)
        self.assertEqual(_column(report, "active")["min"], False)
        self.assertEqual(_column(report, "label")["distinct_count"], 2)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])

    def test_type_drift_lines(self) -> None:
        text = "n,s\n1,x\n\n2,y\noops,z\n4,w\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "n")["type"], "int")
        self.assertEqual(_column(report, "n")["max"], 4)
        self.assertEqual(
            _kinds(report, "type_drift"),
            [
                {
                    "kind": "type_drift",
                    "line": 5,
                    "column": "n",
                    "message": "'oops' is string, expected int",
                }
            ],
        )

    def test_ragged_rows(self) -> None:
        text = 'a,b,c\n1,2,3\n4,5\n"multi\nline",7,8,9\n'
        report = profile_csv(text)
        ragged = _kinds(report, "ragged_row")
        self.assertEqual([(r["line"], r["message"]) for r in ragged], [
            (3, "expected 3 fields, got 2"),
            (4, "expected 3 fields, got 4"),
        ])
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id\n1,a,2\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            _kinds(report, "duplicate_header"),
            [{"kind": "duplicate_header", "line": 2, "column": "id", "message": "header 'id' is repeated"}],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,NULL\n3,x\n", null_threshold=0.5)
        self.assertEqual(_column(report, "b")["null_rate"], round(2 / 3, 6))
        self.assertEqual(_column(report, "a")["null_rate"], 0.0)
        high = _kinds(report, "high_null")
        self.assertEqual([(h["column"], h["line"]) for h in high], [("b", 1)])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\N{BYTE ORDER MARK}"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["anomalies"], [])
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        column = _column(report, "a")
        self.assertEqual((column["type"], column["null_rate"], column["min"]), ("string", 0.0, None))
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-12-31\n2024-13-01\n")
        column = _column(report, "day")
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual([a["line"] for a in _kinds(report, "type_drift")], [4])

    def test_dialect_sniffing(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])

    def test_deterministic_json(self) -> None:
        text = "x,x,y\n1,2\n,,z\nq,3,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        lines = [a["line"] for a in profile_csv(text)["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
