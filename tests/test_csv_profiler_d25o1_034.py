import json
import unittest

from repo_ready.csv_profiler_d25o1_034 import classify_value, profile_csv


def _column(report, name):
    return next(column for column in report["columns"] if column["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertIsNone(classify_value(""))
        self.assertIsNone(classify_value("N/A"))
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("-42"), "int")
        self.assertEqual(classify_value("3.5e2"), "float")
        self.assertEqual(classify_value("1e999"), "string")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("hello"), "string")


class TestProfileCsv(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = (
            "id,price,active,name\n"
            "3,1.5,true,bob\n"
            "1,2,false,alice\n"
            "2,,TRUE,carol\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "name"])
        self.assertEqual(
            _column(report, "id"),
            {
                "index": 1,
                "name": "id",
                "type": "int",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 3,
                "min": 1,
                "max": 3,
            },
        )
        price = _column(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual((price["min"], price["max"]), (1.5, 2.0))
        self.assertEqual(price["null_count"], 1)
        self.assertEqual(price["null_rate"], 0.333333)
        active = _column(report, "active")
        self.assertEqual(active["type"], "bool")
        self.assertEqual((active["min"], active["max"]), (False, True))
        self.assertEqual(active["distinct_count"], 3)
        name = _column(report, "name")
        self.assertEqual(name["type"], "string")
        self.assertEqual((name["min"], name["max"]), ("alice", "carol"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_type_drift_lines(self) -> None:
        text = "qty\n1\n2\n\nabc\n4\n2.5x\n"
        report = profile_csv(text)
        qty = _column(report, "qty")
        self.assertEqual(qty["type"], "int")
        self.assertEqual((qty["min"], qty["max"]), (1, 4))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 5, "column": 1, "name": "qty", "expected": "int", "actual": "string", "value": "abc"},
                {"line": 7, "column": 1, "name": "qty", "expected": "int", "actual": "string", "value": "2.5x"},
            ],
        )

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)
        self.assertEqual(_column(report, "c")["max"], 8)

    def test_multiline_record_reports_first_line(self) -> None:
        text = 'id,note\n1,"two\nlines"\n2\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])

    def test_duplicate_headers(self) -> None:
        text = "\nid,name,id,name,x\n1,a,2,b,c\n"
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 2, "name": "id", "columns": [1, 3]},
                {"line": 2, "name": "name", "columns": [2, 4]},
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n4,\n"
        report = profile_csv(text, null_threshold=0.75)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": 2, "name": "b", "null_rate": 0.75, "lines": [2, 3, 5]}],
        )
        self.assertEqual(profile_csv(text, null_threshold=0.8)["anomalies"]["high_null_columns"], [])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["header_line"], None)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(
                report["anomalies"],
                {"ragged_rows": [], "duplicate_headers": [], "high_null_columns": [], "type_drift": []},
            )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            report["columns"][0],
            {
                "index": 1,
                "name": "a",
                "type": "string",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 0,
                "min": None,
                "max": None,
            },
        )
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_iso_dates(self) -> None:
        text = "when\n2024-03-01\n2023-12-31\n2024-02-30\n2024-01-15\n"
        report = profile_csv(text)
        when = _column(report, "when")
        self.assertEqual(when["type"], "iso_date")
        self.assertEqual((when["min"], when["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [{"line": 4, "column": 1, "name": "when", "expected": "iso_date", "actual": "string", "value": "2024-02-30"}],
        )

    def test_dialect_sniffing(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";", "quotechar": '"'})
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(profile_csv("only\n1\n")["dialect"]["delimiter"], ",")
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter="|")["columns"][1]["max"], 2)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "x,y,x\n1,2024-01-01,true\n2.5,,false\nz,1,maybe,extra\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first), profile_csv(text))


if __name__ == "__main__":
    unittest.main()
