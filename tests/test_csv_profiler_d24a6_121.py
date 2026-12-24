import json
import unittest

from repo_ready.csv_profiler_d24a6_121 import classify_value, profile_csv


def _column(report, name):
    return next(col for col in report["columns"] if col["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_types(self) -> None:
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("-42"), "int")
        self.assertEqual(classify_value("3.5e2"), "float")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("hello"), "string")
        self.assertIsNone(classify_value(""))
        self.assertIsNone(classify_value("N/A"))


class TestProfileCsv(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,9.5,true,2024-01-15,ann\n"
            "2,10,false,2023-12-31,bob\n"
            "3,,TRUE,2024-03-01,ann\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["dialect"], {"delimiter": ","})
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [col["name"] for col in report["columns"]],
            ["id", "price", "active", "joined", "name"],
        )
        id_col = _column(report, "id")
        self.assertEqual((id_col["type"], id_col["min"], id_col["max"]), ("int", 1, 3))
        price = _column(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual((price["min"], price["max"]), (9.5, 10.0))
        self.assertEqual(price["null_count"], 1)
        self.assertAlmostEqual(price["null_rate"], 0.333333)
        active = _column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        name = _column(report, "name")
        self.assertEqual((name["type"], name["distinct_count"]), ("string", 2))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-05-01\n2023-11-30\n2024-02-29\n")
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-11-30", "2024-05-01"))

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "id,qty\n1,5\n2,abc\n3,7\n4,2024-01-01\n"
        report = profile_csv(text)
        qty = _column(report, "qty")
        self.assertEqual(qty["type"], "int")
        self.assertEqual(qty["type_counts"], {"int": 2, "iso_date": 1, "string": 1})
        self.assertEqual((qty["min"], qty["max"]), (5, 7))
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["value"], d["actual"]) for d in drift], [
            (3, "abc", "string"),
            (5, "2024-01-01", "iso_date"),
        ])
        self.assertEqual(drift[0]["expected"], "int")
        self.assertEqual(drift[0]["position"], 2)

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text, delimiter=",")
        self.assertEqual(report["anomalies"]["ragged_rows"], [
            {"line": 3, "expected": 3, "actual": 2},
            {"line": 5, "expected": 3, "actual": 4},
        ])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_multiline_field_uses_record_start_line(self) -> None:
        text = 'a,b\n1,"x\ny"\n2\n'
        report = profile_csv(text, delimiter=",")
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 4, "expected": 2, "actual": 1}],
        )

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(report["anomalies"]["duplicate_headers"], [
            {"name": "id", "line": 1, "positions": [1, 3]},
            {"name": "name", "line": 1, "positions": [2, 4]},
        ])
        self.assertEqual([col["position"] for col in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n"
        report = profile_csv(text, null_threshold=0.5)
        self.assertEqual(report["anomalies"]["high_null_columns"], [
            {"column": "b", "position": 2, "null_rate": 0.666667},
        ])
        self.assertFalse(_column(report, "a")["high_null"])

    def test_all_null_column_has_no_type(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        b = _column(report, "b")
        self.assertIsNone(b["type"])
        self.assertEqual((b["min"], b["max"], b["null_rate"]), (None, None, 1.0))

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])
            self.assertTrue(all(v == [] for v in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(_column(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "x,x,y\n1,2.5,true\n,abc\n2024-01-01,3,false,9\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
