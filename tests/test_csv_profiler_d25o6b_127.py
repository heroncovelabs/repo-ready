import json
import unittest

from repo_ready.csv_profiler_d25o6b_127 import classify_value, profile_csv


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


def _kinds(report: dict, kind: str) -> list[dict]:
    return [anomaly for anomaly in report["anomalies"] if anomaly["kind"] == kind]


class TestClassifyValue(unittest.TestCase):
    def test_types(self) -> None:
        self.assertEqual(classify_value("-12"), "int")
        self.assertEqual(classify_value("3.5"), "float")
        self.assertEqual(classify_value("1e3"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("nan"), "string")
        self.assertIsNone(classify_value(""))
        self.assertIsNone(classify_value("N/A"))


class TestProfileCsv(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,day,label\n"
            "1,2.5,true,2024-01-03,b\n"
            "2,3,false,2023-12-31,a\n"
            "3,,TRUE,2024-01-01,b\n"
        )
        report = profile_csv(text)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "day", "label"])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])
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
        self.assertEqual((price["type"], price["min"], price["max"]), ("float", 2.5, 3.0))
        self.assertEqual((price["null_count"], price["null_rate"]), (1, 0.333333))
        active = _column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        label = _column(report, "label")
        self.assertEqual((label["type"], label["distinct_count"], label["min"], label["max"]), ("string", 2, "a", "b"))
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("when\n2024-03-01\n2023-11-30\n2024-02-29\n")
        when = _column(report, "when")
        self.assertEqual((when["type"], when["min"], when["max"]), ("iso_date", "2023-11-30", "2024-03-01"))

    def test_mixed_types_report_type_drift(self) -> None:
        text = "qty,note\n1,x\n2,y\nmany,z\n4,2024-01-01\n"
        report = profile_csv(text)
        qty = _column(report, "qty")
        self.assertEqual((qty["type"], qty["min"], qty["max"]), ("int", 1, 4))
        self.assertEqual(
            _kinds(report, "type_drift"),
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "column": "qty",
                    "index": 1,
                    "expected": "int",
                    "found": "string",
                    "value": "many",
                },
                {
                    "kind": "type_drift",
                    "line": 5,
                    "column": "note",
                    "index": 2,
                    "expected": "string",
                    "found": "iso_date",
                    "value": "2024-01-01",
                },
            ],
        )

    def test_ragged_rows_with_exact_lines(self) -> None:
        text = 'a,b\n1,2\n\n3\n"4\nx",5,6\n7,8\n'
        report = profile_csv(text)
        self.assertEqual(
            _kinds(report, "ragged_row"),
            [
                {"kind": "ragged_row", "line": 4, "expected": 2, "found": 1},
                {"kind": "ragged_row", "line": 5, "expected": 2, "found": 3},
            ],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(_column(report, "b")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            _kinds(report, "duplicate_header"),
            [
                {"kind": "duplicate_header", "line": 2, "column": "id", "index": 1, "positions": [1, 3]},
                {"kind": "duplicate_header", "line": 2, "column": "name", "index": 2, "positions": [2, 4]},
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,null\n3,4\n")
        self.assertEqual(
            _kinds(report, "high_null"),
            [{"kind": "high_null", "lines": [2, 3], "column": "b", "index": 2, "null_rate": 0.666667}],
        )
        self.assertEqual(_kinds(profile_csv("a,b\n1,\n2,null\n3,4\n", null_rate_threshold=0.9), "high_null"), [])

    def test_all_null_column(self) -> None:
        column = _column(profile_csv("a\n\nNA\n"), "a")
        self.assertEqual((column["type"], column["min"], column["max"], column["null_rate"]), ("string", None, None, 1.0))

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\N{ZERO WIDTH NO-BREAK SPACE}"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"], [])

    def test_delimiter_detection(self) -> None:
        report = profile_csv("a;b\n1;2\n")
        self.assertEqual(report["dialect"], {"delimiter": ";", "quotechar": '"'})
        self.assertEqual(_column(report, "b")["max"], 2)
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")

    def test_anomalies_sorted_and_report_deterministic(self) -> None:
        text = "x,x,y\n1,a,\n2,b\nz,c,\n"
        report = profile_csv(text)
        self.assertEqual(
            [(a["kind"], a.get("line")) for a in report["anomalies"]],
            [("duplicate_header", 1), ("high_null", None), ("ragged_row", 3), ("type_drift", 4)],
        )
        self.assertEqual(json.dumps(report, sort_keys=True), json.dumps(profile_csv(text), sort_keys=True))


if __name__ == "__main__":
    unittest.main()
