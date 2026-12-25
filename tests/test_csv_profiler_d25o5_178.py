import json
import unittest

from repo_ready.csv_profiler_d25o5_178 import (
    detect_delimiter,
    infer_value_type,
    profile_csv,
)


def _column(report, name):
    return next(col for col in report["columns"] if col["name"] == name)


class TestInferValueType(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(infer_value_type("-42"), "int")
        self.assertEqual(infer_value_type("3.5e2"), "float")
        self.assertEqual(infer_value_type("TRUE"), "bool")
        self.assertEqual(infer_value_type("2024-02-29"), "iso_date")
        self.assertEqual(infer_value_type("hello"), "string")

    def test_invalid_iso_date_is_string(self) -> None:
        self.assertEqual(infer_value_type("2023-02-30"), "string")
        self.assertEqual(infer_value_type("2023-1-5"), "string")

    def test_nan_and_inf_are_strings(self) -> None:
        self.assertEqual(infer_value_type("nan"), "string")
        self.assertEqual(infer_value_type("inf"), "string")


class TestDetectDelimiter(unittest.TestCase):
    def test_picks_most_frequent_candidate(self) -> None:
        self.assertEqual(detect_delimiter("a;b;c\n1;2;3\n"), ";")
        self.assertEqual(detect_delimiter("a\tb\n1\t2\n"), "\t")

    def test_defaults_to_comma(self) -> None:
        self.assertEqual(detect_delimiter("single\n1\n"), ",")
        self.assertEqual(detect_delimiter(""), ",")


class TestProfileColumns(unittest.TestCase):
    def test_types_bounds_nulls_and_distinct(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,9.5,true,2024-01-15,ann\n"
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

        id_col = _column(report, "id")
        self.assertEqual(id_col["type"], "int")
        self.assertEqual((id_col["min"], id_col["max"]), (1, 3))
        self.assertEqual(id_col["distinct_count"], 3)

        price = _column(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual((price["min"], price["max"]), (9.5, 10.0))
        self.assertEqual(price["null_count"], 1)
        self.assertAlmostEqual(price["null_rate"], 0.333333)

        active = _column(report, "active")
        self.assertEqual(active["type"], "bool")
        self.assertEqual((active["min"], active["max"]), (False, True))

        name = _column(report, "name")
        self.assertEqual(name["type"], "string")
        self.assertEqual(name["distinct_count"], 2)
        self.assertEqual((name["min"], name["max"]), ("ann", "bob"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-12-31\nNA\n2024-01-15\n")
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual(day["min"], "2023-12-31")
        self.assertEqual(day["max"], "2024-03-01")
        self.assertEqual(day["null_count"], 1)

    def test_mixed_types_report_type_drift(self) -> None:
        text = "qty,label\n1,a\n2,b\nmany,c\n4.5,d\n"
        report = profile_csv(text)
        qty = _column(report, "qty")
        self.assertEqual(qty["type"], "string")
        self.assertEqual(qty["min"], "1")
        self.assertEqual(qty["max"], "many")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "position": 1,
                    "column": "qty",
                    "expected": "float",
                    "actual": "string",
                }
            ],
        )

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
        self.assertEqual(report["anomalies"]["high_null_columns"], [])


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_use_physical_line_numbers(self) -> None:
        text = 'a,b,c\n1,2,3\n\n4,5\n"multi\nline",x,y,z\n7,8,9\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 4, "expected": 3, "actual": 2},
                {"line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 2, "name": "id", "positions": [1, 3]},
                {"line": 2, "name": "name", "positions": [2, 4]},
            ],
        )
        self.assertEqual([col["position"] for col in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,null\n3,x\n4,N/A\n"
        report = profile_csv(text, null_threshold=0.5)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"position": 2, "column": "b", "null_rate": 0.75, "lines": [2, 3, 5]}],
        )

    def test_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)


class TestReportShape(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])
            self.assertTrue(all(not items for items in report["anomalies"].values()))

    def test_semicolon_dialect(self) -> None:
        report = profile_csv("x;y\n1;2\n")
        self.assertEqual(report["dialect"], {"delimiter": ";", "quotechar": '"'})
        self.assertEqual(_column(report, "y")["max"], 2)

    def test_deterministic_and_json_serializable(self) -> None:
        text = "\N{ZERO WIDTH NO-BREAK SPACE}a,a,b\n1,2\n2024-01-01,x,y,z\n,,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first)["columns"][0]["name"], "a")


if __name__ == "__main__":
    unittest.main()
