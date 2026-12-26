import json
import unittest

from repo_ready.csv_profiler_d25o6b_078 import classify_value, profile_csv


def _column(report, name):
    return next(column for column in report["columns"] if column["name"] == name)


def _kinds(report):
    return [(anomaly["kind"], anomaly["line"], anomaly["column"]) for anomaly in report["anomalies"]]


class TestClassifyValue(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(classify_value(" 42 "), ("int", 42))
        self.assertEqual(classify_value("-1.5e2"), ("float", -150.0))
        self.assertEqual(classify_value("TRUE"), ("bool", True))
        self.assertEqual(classify_value("2024-02-29"), ("iso_date", "2024-02-29"))
        self.assertEqual(classify_value("hello"), ("string", "hello"))

    def test_nulls_and_non_numbers(self) -> None:
        for value in ("", "  ", "NA", "n/a", "NULL", "None"):
            self.assertEqual(classify_value(value), (None, None))
        self.assertEqual(classify_value("nan"), ("string", "nan"))
        self.assertEqual(classify_value("1e999"), ("string", "1e999"))
        self.assertEqual(classify_value("2023-02-29"), ("string", "2023-02-29"))


class TestProfileCsv(unittest.TestCase):
    def test_column_profiles(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,9.5,true,2024-01-05,ann\n"
            "2,10,false,2023-12-31,bob\n"
            "3,,true,2024-03-01,ann\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["dialect"], {"delimiter": ","})
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [(c["position"], c["name"], c["type"]) for c in report["columns"]],
            [(1, "id", "int"), (2, "price", "float"), (3, "active", "bool"),
             (4, "joined", "iso_date"), (5, "name", "string")],
        )
        self.assertEqual(
            _column(report, "id"),
            {"position": 1, "name": "id", "type": "int", "null_count": 0, "null_rate": 0.0,
             "distinct_count": 3, "min": 1, "max": 3},
        )
        price = _column(report, "price")
        self.assertEqual((price["null_count"], price["null_rate"]), (1, 0.333333))
        self.assertEqual((price["min"], price["max"]), (9.5, 10.0))
        self.assertEqual((_column(report, "active")["min"], _column(report, "active")["max"]), (False, True))
        self.assertEqual(_column(report, "name")["distinct_count"], 2)
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates_bounds(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-12-31\n2024-02-29\n")
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-03-01"))

    def test_mixed_types_report_type_drift(self) -> None:
        text = "id,qty\n1,5\n2,five\n3,7\nx,2024-01-01\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "id")["type"], "int")
        qty = _column(report, "qty")
        self.assertEqual(qty["type"], "int")
        self.assertEqual((qty["min"], qty["max"], qty["distinct_count"]), (5, 7, 4))
        self.assertEqual(
            _kinds(report),
            [("type_drift", 3, "qty"), ("type_drift", 5, "id"), ("type_drift", 5, "qty")],
        )
        self.assertIn("expects int, found string", report["anomalies"][0]["message"])

    def test_ints_widen_to_float_without_drift(self) -> None:
        report = profile_csv("x\n1\n2.5\n3\n")
        x = _column(report, "x")
        self.assertEqual((x["type"], x["min"], x["max"]), ("float", 1.0, 3.0))
        self.assertEqual(report["anomalies"], [])

    def test_ragged_rows_use_record_start_lines(self) -> None:
        text = 'a,b,c\n1,2,3\n\n4,5\n"multi\nline",7,8,9\n10,11,12\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(
            _kinds(report),
            [("ragged_row", 4, None), ("ragged_row", 5, None), ("type_drift", 5, "a")],
        )
        self.assertEqual(report["anomalies"][0]["message"], "expected 3 fields, found 2")
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,id\n1,a,2,b,3\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(_kinds(report), [("duplicate_header", 2, "id"), ("duplicate_header", 2, "name")])
        self.assertEqual(report["anomalies"][0]["message"], "header 'id' appears at columns 1, 3, 5")
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(_kinds(report), [("high_null", None, "b")])
        self.assertEqual(profile_csv(text, max_null_rate=0.7)["anomalies"], [])

    def test_all_null_column_is_string(self) -> None:
        column = _column(profile_csv("a\n\"\"\nNA\n", max_null_rate=1.0), "a")
        self.assertEqual((column["type"], column["null_rate"], column["min"]), ("string", 1.0, None))

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            report = profile_csv(text)
            self.assertEqual(report["header_line"], None)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([(c["type"], c["null_rate"]) for c in report["columns"]], [("string", 0.0)] * 2)
        self.assertEqual(report["anomalies"], [])

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(profile_csv("a;b\n1;2\n", delimiter=",")["columns"][0]["name"], "a;b")

    def test_deterministic_json_report(self) -> None:
        text = "id,id,v\n1,2,3\n4,5\n6,7,x\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        self.assertEqual(json.loads(first), profile_csv(text))


if __name__ == "__main__":
    unittest.main()
