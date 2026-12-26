import json
import unittest

from repo_ready.csv_profiler_d26o7a_003 import classify_value, profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-3.5e2"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("inf"), "string")
        self.assertEqual(classify_value("hello"), "string")


class TestProfileColumns(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "1,9.5,true,2024-01-05,b\n"
            "2,10,false,2023-12-31,a\n"
            "3,,yes,2024-03-01,c\n"
        )
        report = profile_csv(text)
        self.assertEqual([col["name"] for col in report["columns"]], ["id", "price", "active", "joined", "label"])
        self.assertEqual(
            column(report, "id"),
            {
                "index": 0,
                "name": "id",
                "type": "int",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 3,
                "min": 1,
                "max": 3,
            },
        )
        price = column(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual((price["min"], price["max"]), (9.5, 10.0))
        self.assertEqual(price["null_count"], 1)
        self.assertAlmostEqual(price["null_rate"], 0.333333)
        self.assertEqual(column(report, "active")["type"], "bool")
        self.assertEqual(column(report, "label")["type"], "string")
        self.assertEqual((column(report, "label")["min"], column(report, "label")["max"]), ("a", "c"))
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-12-31\n2024-03-01\n")
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual(day["distinct_count"], 2)
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-03-01"))

    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "name,age\nalice,30\nbob,unknown\ncarol,41\ndan,2024-01-01\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "age")["type"], "string")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 3, "index": 1, "name": "age", "expected": "int", "actual": "string"},
                {"line": 5, "index": 1, "name": "age", "expected": "int", "actual": "iso_date"},
            ],
        )

    def test_int_and_float_mix_is_float_without_drift(self) -> None:
        report = profile_csv("x\n1\n2.5\n3\n")
        self.assertEqual(column(report, "x")["type"], "float")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_null_tokens_and_high_null_columns(self) -> None:
        text = "a,b\n1,NA\n2,\n3,null\n4,x\n"
        report = profile_csv(text)
        b = column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (3, 0.75, 1))
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"index": 1, "name": "b", "null_rate": 0.75}],
        )
        self.assertEqual(profile_csv(text, high_null_threshold=0.8)["anomalies"]["high_null_columns"], [])


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_use_physical_line_numbers(self) -> None:
        text = 'a,b,c\n1,2,3\n\n4,5\n"multi\nline",7,8\n9,10,11,12\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 4, "expected_fields": 3, "actual_fields": 2},
                {"line": 7, "expected_fields": 3, "actual_fields": 4},
            ],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "indexes": [0, 2], "line": 2},
                {"name": "name", "indexes": [1, 3], "line": 2},
            ],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [0, 1, 2, 3, 4])
        self.assertEqual(column(report, "x")["type"], "string")

    def test_type_drift_line_follows_multiline_record(self) -> None:
        text = 'note,n\n"two\nlines",1\nok,oops\n'
        drift = profile_csv(text)["anomalies"]["type_drift"]
        self.assertEqual([entry["line"] for entry in drift], [4])


class TestInputsAndOutput(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["anomalies"]["ragged_rows"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(column(report, "a")["min"], None)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_sniffs_and_overrides_delimiter(self) -> None:
        text = "a;b\n1;x\n2;y\n"
        self.assertEqual(profile_csv(text)["dialect"]["delimiter"], ";")
        self.assertEqual([col["name"] for col in profile_csv(text)["columns"]], ["a", "b"])
        self.assertEqual(len(profile_csv(text, delimiter=",")["columns"]), 1)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,v\n1,2024-01-01\n2,x\n3,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first)["columns"][1]["name"], "v")

    def test_rejects_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
