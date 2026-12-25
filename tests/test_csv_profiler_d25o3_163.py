import json
import unittest

from repo_ready.csv_profiler_d25o3_163 import (
    BOOL,
    FLOAT,
    INT,
    ISO_DATE,
    STRING,
    classify_value,
    profile_csv,
)


def column(report, name):
    return next(col for col in report["columns"] if col["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(classify_value("42"), INT)
        self.assertEqual(classify_value("-7"), INT)
        self.assertEqual(classify_value("3.5"), FLOAT)
        self.assertEqual(classify_value("1e3"), FLOAT)
        self.assertEqual(classify_value("TRUE"), BOOL)
        self.assertEqual(classify_value("2024-02-29"), ISO_DATE)
        self.assertEqual(classify_value("2023-02-29"), STRING)
        self.assertEqual(classify_value("nan"), STRING)
        self.assertEqual(classify_value("inf"), STRING)
        self.assertEqual(classify_value("hello"), STRING)


class TestProfileCsv(unittest.TestCase):
    def test_infers_types_bounds_nulls_and_distinct(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,9.5,true,2024-01-05,ann\n"
            "2,10,false,2023-12-31,bob\n"
            "3,,TRUE,2024-03-01,ann\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [col["name"] for col in report["columns"]],
            ["id", "price", "active", "joined", "name"],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["header_line"], 1)

        ids = column(report, "id")
        self.assertEqual((ids["type"], ids["min"], ids["max"]), (INT, 1, 3))
        self.assertEqual(ids["distinct_count"], 3)

        price = column(report, "price")
        self.assertEqual(price["type"], FLOAT)
        self.assertEqual((price["min"], price["max"]), (9.5, 10.0))
        self.assertEqual(price["null_count"], 1)
        self.assertAlmostEqual(price["null_rate"], 0.333333)

        active = column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), (BOOL, False, True))

        name = column(report, "name")
        self.assertEqual(name["type"], STRING)
        self.assertEqual(name["distinct_count"], 2)
        self.assertEqual((name["min"], name["max"]), ("ann", "bob"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-12-31\n2024-02-29\n")
        day = column(report, "day")
        self.assertEqual(day["type"], ISO_DATE)
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-03-01"))

    def test_invalid_iso_date_is_type_drift(self) -> None:
        report = profile_csv("day\n2024-03-01\n2024-13-01\n2024-02-29\n")
        self.assertEqual(column(report, "day")["type"], ISO_DATE)
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 3,
                    "index": 0,
                    "name": "day",
                    "value": "2024-13-01",
                    "expected_type": ISO_DATE,
                    "actual_type": STRING,
                }
            ],
        )

    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "qty,label\n1,a\n2,b\nmany,c\n4,d\n5.5,e\n"
        report = profile_csv(text)
        qty = column(report, "qty")
        self.assertEqual(qty["type"], FLOAT)
        self.assertEqual((qty["min"], qty["max"]), (1.0, 5.5))
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["value"]) for d in drift], [(4, "many")])
        self.assertEqual(drift[0]["actual_type"], STRING)

    def test_type_tie_resolves_to_more_general_type(self) -> None:
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(column(report, "v")["type"], STRING)
        self.assertEqual(report["anomalies"]["type_drift"], [])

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
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_line_numbers_account_for_blank_and_multiline_records(self) -> None:
        text = 'a,b\n\n"multi\nline",1\n2\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 5, "expected": 2, "actual": 1}],
        )

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,3\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 1, "name": "id", "indices": [0, 2]},
                {"line": 1, "name": "name", "indices": [1, 3]},
            ],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n4,null\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"index": 1, "name": "b", "null_rate": 0.75}],
        )
        report = profile_csv(text, high_null_threshold=0.8)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\N{ZERO WIDTH NO-BREAK SPACE}"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["columns"], [])
            self.assertTrue(all(v == [] for v in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            [
                (col["name"], col["type"], col["null_rate"], col["min"])
                for col in report["columns"]
            ],
            [("a", STRING, 0.0, None), ("b", STRING, 0.0, None)],
        )
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(column(report, "a")["type"], INT)
        report = profile_csv("a;b\n1;x\n", delimiter=",")
        self.assertEqual([col["name"] for col in report["columns"]], ["a;b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,when,id\n1,2024-01-01,x\n2,oops\nz,2024-01-02,y\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first)["dialect"]["delimiter"], ",")


if __name__ == "__main__":
    unittest.main()
