import json
import unittest

from repo_ready.csv_profiler_d26o8a_027 import (
    detect_delimiter,
    infer_value_type,
    profile_csv,
)


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class TestInferValueType(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(infer_value_type("42"), "int")
        self.assertEqual(infer_value_type("-7"), "int")
        self.assertEqual(infer_value_type("3.5"), "float")
        self.assertEqual(infer_value_type("1e3"), "float")
        self.assertEqual(infer_value_type("TRUE"), "bool")
        self.assertEqual(infer_value_type("false"), "bool")
        self.assertEqual(infer_value_type("2024-02-29"), "iso_date")
        self.assertEqual(infer_value_type("hello"), "string")

    def test_invalid_iso_date_is_string(self) -> None:
        self.assertEqual(infer_value_type("2023-02-29"), "string")
        self.assertEqual(infer_value_type("2024-13-01"), "string")

    def test_nan_and_inf_are_strings(self) -> None:
        self.assertEqual(infer_value_type("nan"), "string")
        self.assertEqual(infer_value_type("inf"), "string")


class TestDetectDelimiter(unittest.TestCase):
    def test_candidates(self) -> None:
        self.assertEqual(detect_delimiter("a;b;c\n1;2;3\n"), ";")
        self.assertEqual(detect_delimiter("a\tb\n"), "\t")
        self.assertEqual(detect_delimiter("a|b\n"), "|")
        self.assertEqual(detect_delimiter("single\n"), ",")

    def test_semicolon_csv_is_profiled(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(column(report, "a")["type"], "int")


class TestProfileColumns(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = (
            "id,price,active,name\n"
            "1,2.5,true,alice\n"
            "2,3,false,bob\n"
            "3,,TRUE,alice\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 4)
        self.assertEqual(
            [col["name"] for col in report["columns"]],
            ["id", "price", "active", "name"],
        )
        self.assertEqual(
            [col["type"] for col in report["columns"]],
            ["int", "float", "bool", "string"],
        )

        ids = column(report, "id")
        self.assertEqual((ids["min"], ids["max"]), (1, 3))
        self.assertEqual(ids["distinct_count"], 3)

        price = column(report, "price")
        self.assertEqual((price["min"], price["max"]), (2.5, 3.0))
        self.assertEqual(price["null_count"], 1)
        self.assertEqual(price["null_rate"], round(1 / 3, 6))
        self.assertEqual(price["type_counts"], {"int": 1, "float": 1})

        active = column(report, "active")
        self.assertEqual((active["min"], active["max"]), (False, True))

        name = column(report, "name")
        self.assertEqual(name["distinct_count"], 2)
        self.assertEqual((name["min"], name["max"]), ("alice", "bob"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n2024-01-15\n"
        day = column(profile_csv(text), "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-03-01"))

    def test_null_tokens(self) -> None:
        text = "a\nNULL\nn/a\nNA\nNone\n5\n"
        col = column(profile_csv(text), "a")
        self.assertEqual(col["null_count"], 4)
        self.assertEqual(col["null_rate"], 0.8)
        self.assertEqual(col["type"], "int")
        self.assertEqual(col["distinct_count"], 1)


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_line_numbers(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_multiline_quoted_field_keeps_start_lines(self) -> None:
        text = 'a,b\n1,"line one\nline two"\nx,y\n'
        drift = profile_csv(text)["anomalies"]["type_drift"]
        self.assertEqual(
            [(item["line"], item["column"], item["value"]) for item in drift],
            [(4, "a", "x")],
        )

    def test_duplicate_headers(self) -> None:
        text = "\nid,name,id,name,id\n1,a,2,b,3\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 2, "name": "id", "indexes": [0, 2, 4]},
                {"line": 2, "name": "name", "indexes": [1, 3]},
            ],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "index": 1, "null_rate": round(2 / 3, 6)}],
        )
        self.assertEqual(
            profile_csv(text, high_null_threshold=0.9)["anomalies"]["high_null_columns"],
            [],
        )

    def test_type_drift_rows(self) -> None:
        text = (
            "qty,when\n"
            "1,2024-01-01\n"
            "two,2024-01-02\n"
            "3,soon\n"
            "4.5,2024-01-03\n"
        )
        report = profile_csv(text)
        self.assertEqual(column(report, "qty")["type"], "float")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 3,
                    "column": "qty",
                    "index": 0,
                    "value": "two",
                    "expected_type": "float",
                    "actual_type": "string",
                },
                {
                    "line": 4,
                    "column": "when",
                    "index": 1,
                    "value": "soon",
                    "expected_type": "iso_date",
                    "actual_type": "string",
                },
            ],
        )
        self.assertEqual(column(report, "qty")["max"], 4.5)


class TestEmptyAndDeterminism(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   "):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertFalse(report["dialect"]["has_header"])
                self.assertTrue(
                    all(items == [] for items in report["anomalies"].values())
                )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        a = column(report, "a")
        self.assertEqual(a["type"], "string")
        self.assertEqual(a["null_rate"], 0.0)
        self.assertIsNone(a["min"])
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "b,a,b\n1,2024-01-01,x\n2.5,,y\nz,2024-02-02\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first), profile_csv(text))


if __name__ == "__main__":
    unittest.main()
