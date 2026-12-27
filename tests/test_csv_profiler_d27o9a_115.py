import json
import unittest

from repo_ready.csv_profiler_d27o9a_115 import profile_csv


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


def _kinds(report: dict, kind: str) -> list[dict]:
    return [anomaly for anomaly in report["anomalies"] if anomaly["kind"] == kind]


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "3,1.5,true,2024-02-29,bob\n"
            "1,-2,FALSE,2023-12-31,alice\n"
            "2,1e2,true,2024-01-01,carol\n"
        )
        report = profile_csv(text)
        types = [column["type"] for column in report["columns"]]
        self.assertEqual(types, ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        price = _column(report, "price")
        self.assertEqual((price["min"], price["max"]), (-2.0, 100.0))
        self.assertEqual(price["type_counts"], {"int": 1, "float": 2})
        active = _column(report, "active")
        self.assertEqual((active["min"], active["max"]), (False, True))
        self.assertEqual(active["distinct_count"], 2)
        self.assertEqual(_column(report, "name")["min"], "alice")
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-01-15\n\n2024-12-31\n"
        report = profile_csv(text)
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-01-15", "2024-12-31"))
        self.assertEqual(report["row_count"], 3)

    def test_invalid_calendar_date_is_string(self) -> None:
        report = profile_csv("day\n2023-02-30\n")
        self.assertEqual(_column(report, "day")["type"], "string")

    def test_mixed_types_and_type_drift_lines(self) -> None:
        text = "qty,note\n1,a\n2,b\noops,c\n4,7\n5,d\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "qty")["type"], "string")
        self.assertEqual(_column(report, "qty")["type_counts"], {"int": 4, "string": 1})
        drift = _kinds(report, "type_drift")
        self.assertEqual(
            [(item["line"], item["column"], item["expected"], item["found"]) for item in drift],
            [(4, "qty", "int", "string"), (5, "note", "string", "int")],
        )

    def test_nulls_and_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n,null\n4,x\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "a")["null_rate"], 0.25)
        self.assertEqual(_column(report, "b")["null_count"], 3)
        self.assertEqual(_column(report, "b")["null_rate"], 0.75)
        self.assertEqual(
            _kinds(report, "high_null"),
            [{"kind": "high_null", "line": 1, "column": "b", "index": 1, "null_rate": 0.75}],
        )

    def test_all_null_column_has_no_bounds(self) -> None:
        column = _column(profile_csv("a,b\n1,\n2,\n"), "b")
        self.assertEqual((column["type"], column["min"], column["max"]), ("string", None, None))


class TestStructuralAnomalies(unittest.TestCase):
    def test_ragged_rows_with_exact_lines(self) -> None:
        text = 'a,b,c\n1,2,3\n\n4,5\n"multi\nline",2,3,4\n7,8,9\n'
        report = profile_csv(text)
        self.assertEqual(
            _kinds(report, "ragged_row"),
            [
                {"kind": "ragged_row", "line": 4, "expected": 3, "found": 2},
                {"kind": "ragged_row", "line": 5, "expected": 3, "found": 4},
            ],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)
        self.assertEqual(report["row_count"], 4)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id, name\n1,a,2,b\n")
        self.assertEqual(
            _kinds(report, "duplicate_header"),
            [
                {"kind": "duplicate_header", "line": 1, "column": "id", "index": 0, "indexes": [0, 2]},
                {"kind": "duplicate_header", "line": 1, "column": "name", "index": 1, "indexes": [1, 3]},
            ],
        )
        self.assertEqual([column["index"] for column in report["columns"]], [0, 1, 2, 3])

    def test_header_after_blank_lines(self) -> None:
        report = profile_csv("\n\nx\n1\nabc\n")
        self.assertEqual(report["header_line"], 3)
        self.assertEqual([item["line"] for item in _kinds(report, "type_drift")], [5])


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(_column(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["anomalies"], [])

    def test_delimiter_detection_and_override(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        report = profile_csv("a;b\n1;2\n", delimiter=",")
        self.assertEqual([column["name"] for column in report["columns"]], ["a;b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "k,k,v\n1,2,3\n4,x\n,y,2024-01-01\n"
        first = json.dumps(profile_csv(text), sort_keys=True, allow_nan=False)
        second = json.dumps(profile_csv(text), sort_keys=True, allow_nan=False)
        self.assertEqual(first, second)
        lines = [item["line"] for item in profile_csv(text)["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
