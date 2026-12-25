import json
import unittest

from repo_ready.csv_profiler_d25o3_127 import classify_value, profile_csv


def _column(report, name):
    return next(column for column in report["columns"] if column["name"] == name)


def _kinds(report, kind):
    return [item for item in report["anomalies"] if item["kind"] == kind]


class ClassifyValueTests(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertIsNone(classify_value(""))
        self.assertIsNone(classify_value("N/A"))
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("-42"), "int")
        self.assertEqual(classify_value("3.5"), "float")
        self.assertEqual(classify_value("1e3"), "float")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("nan"), "string")
        self.assertEqual(classify_value("hello"), "string")


class ProfileCsvTests(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = "id,score,active,name\n1,2.5,true,bob\n2,3,false,alice\n3,-1.0,true,carol\n"
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "score", "active", "name"])
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4])

        ident = _column(report, "id")
        self.assertEqual((ident["type"], ident["min"], ident["max"]), ("int", 1, 3))
        score = _column(report, "score")
        self.assertEqual((score["type"], score["min"], score["max"]), ("float", -1.0, 3.0))
        active = _column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        self.assertEqual(active["distinct_count"], 2)
        name = _column(report, "name")
        self.assertEqual((name["type"], name["min"], name["max"]), ("string", "alice", "carol"))
        self.assertEqual(report["anomalies"], [])

    def test_type_drift_rows_report_line_numbers(self) -> None:
        text = "id,amount\n1,10\n2,oops\n\n3,30\n4,true\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "amount")["type"], "int")
        drift = _kinds(report, "type_drift")
        self.assertEqual(
            [(item["line"], item["column"], item["actual"], item["value"]) for item in drift],
            [(3, "amount", "string", "oops"), (6, "amount", "bool", "true")],
        )
        self.assertEqual(_column(report, "amount")["min"], 10)
        self.assertEqual(_column(report, "amount")["max"], 30)

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = _kinds(report, "ragged_row")
        self.assertEqual(
            [(item["line"], item["expected"], item["actual"]) for item in ragged],
            [(3, 3, 2), (4, 3, 4)],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_line_numbers_follow_multiline_quoted_fields(self) -> None:
        text = 'id,note\n1,"first\nsecond"\n2,x,extra\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual([item["line"] for item in _kinds(report, "ragged_row")], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,c\n")
        duplicates = _kinds(report, "duplicate_header")
        self.assertEqual(
            [(item["column"], item["positions"], item["line"]) for item in duplicates],
            [("id", [1, 3], 1), ("name", [2, 4], 1)],
        )
        self.assertEqual(len(report["columns"]), 5)

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n"
        report = profile_csv(text)
        b = _column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"]), (2, 0.666667))
        high = _kinds(report, "high_null_column")
        self.assertEqual([(item["column"], item["line"]) for item in high], [("b", 1)])
        self.assertEqual(_kinds(profile_csv(text, high_null_threshold=0.9), "high_null_column"), [])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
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

    def test_iso_dates(self) -> None:
        text = "when\n2024-03-01\n2023-12-31\n2024-02-30\n2024-01-15\n"
        report = profile_csv(text)
        when = _column(report, "when")
        self.assertEqual(when["type"], "iso_date")
        self.assertEqual((when["min"], when["max"]), ("2023-12-31", "2024-03-01"))
        drift = _kinds(report, "type_drift")
        self.assertEqual([(item["line"], item["value"]) for item in drift], [(4, "2024-02-30")])

    def test_dialect_sniffing_and_override(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["column_count"], 2)
        report = profile_csv("a|b\n1|2\n", delimiter=",")
        self.assertEqual(report["column_count"], 1)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,id,v\n1,2,x\n3\n4,5,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        lines = [item["line"] for item in profile_csv(text)["anomalies"]]
        self.assertEqual(lines, sorted(lines))

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n")
        with self.assertRaises(ValueError):
            profile_csv("a\n", high_null_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
