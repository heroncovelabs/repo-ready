import json
import unittest

from repo_ready.csv_profiler_d26o8b_115 import classify, detect_delimiter, profile_csv


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


def _kinds(report: dict, kind: str) -> list[dict]:
    return [anomaly for anomaly in report["anomalies"] if anomaly["kind"] == kind]


class TestClassify(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(classify("-12"), "int")
        self.assertEqual(classify("3.5"), "float")
        self.assertEqual(classify("1e3"), "float")
        self.assertEqual(classify("TRUE"), "bool")
        self.assertEqual(classify("2024-02-29"), "iso_date")
        self.assertEqual(classify("2023-02-29"), "string")
        self.assertEqual(classify("nan"), "string")
        self.assertEqual(classify("hello"), "string")


class TestProfile(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \r\n"):
            report = profile_csv(text)
            self.assertEqual(report["header"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            _column(report, "a"),
            {
                "position": 1,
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

    def test_column_types_and_bounds(self) -> None:
        text = (
            "id,score,active,joined,name\n"
            "1,2.5,true,2024-01-05,bob\n"
            "2,3,False,2023-12-31,alice\n"
            "3,-1.25,true,2024-03-01,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual([c["name"] for c in report["columns"]],
                         ["id", "score", "active", "joined", "name"])
        self.assertEqual([c["type"] for c in report["columns"]],
                         ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        self.assertEqual((_column(report, "score")["min"], _column(report, "score")["max"]),
                         (-1.25, 3.0))
        self.assertEqual((_column(report, "active")["min"], _column(report, "active")["max"]),
                         (False, True))
        self.assertEqual(_column(report, "name")["distinct_count"], 2)
        self.assertEqual((_column(report, "name")["min"], _column(report, "name")["max"]),
                         ("alice", "bob"))
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-02-29\n2023-01-01\n\n2024-12-31\n2024-13-01\n"
        report = profile_csv(text)
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-01-01", "2024-12-31"))
        self.assertEqual(
            _kinds(report, "type_drift"),
            [{
                "kind": "type_drift",
                "line": 6,
                "position": 1,
                "column": "day",
                "expected": "iso_date",
                "actual": "string",
                "value": "2024-13-01",
            }],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,flag\n1,true\n2,yes\nabc,false\n4,true\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "qty")["type"], "int")
        self.assertEqual(_column(report, "qty")["max"], 4)
        drift = _kinds(report, "type_drift")
        self.assertEqual([(a["line"], a["column"], a["value"]) for a in drift],
                         [(3, "flag", "yes"), (4, "qty", "abc")])

    def test_int_and_float_mix_is_float(self) -> None:
        report = profile_csv("x\n1\n2.5\n3\n")
        self.assertEqual(_column(report, "x")["type"], "float")
        self.assertEqual(_kinds(report, "type_drift"), [])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            _kinds(report, "ragged_row"),
            [
                {"kind": "ragged_row", "line": 3, "position": 0, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 4, "position": 0, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_line_numbers_follow_multiline_quotes(self) -> None:
        text = 'a,b\n"x\ny",1\n2\n'
        report = profile_csv(text)
        self.assertEqual([a["line"] for a in _kinds(report, "ragged_row")], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id, name\n1,a,2,b\n")
        self.assertEqual(
            _kinds(report, "duplicate_header"),
            [
                {"kind": "duplicate_header", "line": 1, "position": 1,
                 "column": "id", "positions": [1, 3]},
                {"kind": "duplicate_header", "line": 1, "position": 2,
                 "column": "name", "positions": [2, 4]},
            ],
        )
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n4,null\n"
        report = profile_csv(text)
        b = _column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(
            _kinds(report, "high_null"),
            [{"kind": "high_null", "line": 2, "position": 2, "column": "b",
              "null_rate": 0.75, "lines": [2, 3, 5]}],
        )
        self.assertEqual(_kinds(profile_csv(text, high_null_threshold=0.8), "high_null"), [])

    def test_delimiter_detection(self) -> None:
        self.assertEqual(detect_delimiter("a;b;c\n1;2;3\n"), ";")
        self.assertEqual(detect_delimiter("a\tb\n"), "\t")
        self.assertEqual(detect_delimiter("a\n"), ",")
        report = profile_csv("a|b\n1|2\n")
        self.assertEqual(report["dialect"]["delimiter"], "|")
        self.assertEqual(report["header"], ["a", "b"])

    def test_deterministic_and_json_serializable(self) -> None:
        text = "z,a,z\n1,x,2\n,y\nq,2024-01-01,3,4\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        lines = [a["line"] for a in profile_csv(text)["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
