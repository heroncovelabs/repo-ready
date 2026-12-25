import json
import unittest

from repo_ready.csv_profiler_d24e1_209 import infer_type, profile_csv


def _column(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestInferType(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(infer_type("42"), "int")
        self.assertEqual(infer_type("-7"), "int")
        self.assertEqual(infer_type("3.5"), "float")
        self.assertEqual(infer_type("1e3"), "float")
        self.assertEqual(infer_type("TRUE"), "bool")
        self.assertEqual(infer_type("2024-02-29"), "iso_date")
        self.assertEqual(infer_type("hello"), "string")

    def test_nulls(self) -> None:
        for value in ("", "  ", "NA", "n/a", "null", "None"):
            self.assertIsNone(infer_type(value), value)

    def test_invalid_iso_date_is_string(self) -> None:
        self.assertEqual(infer_type("2023-02-30"), "string")
        self.assertEqual(infer_type("20240101"), "int")


class TestProfileCsv(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,when,label\n"
            "1,2.5,true,2024-01-03,b\n"
            "2,3,false,2023-12-31,a\n"
            "3,,true,2024-06-01,a\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [c["name"] for c in report["columns"]],
            ["id", "price", "active", "when", "label"],
        )
        self.assertEqual(
            _column(report, "id"),
            {
                "position": 1,
                "name": "id",
                "type": "int",
                "type_counts": {"int": 3},
                "non_null_count": 3,
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 3,
                "min": 1,
                "max": 3,
            },
        )
        price = _column(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual((price["min"], price["max"]), (2.5, 3.0))
        self.assertEqual(price["null_rate"], round(1 / 3, 6))
        active = _column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        label = _column(report, "label")
        self.assertEqual((label["type"], label["distinct_count"]), ("string", 2))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        text = "when\n2024-03-01\n2023-11-15\n2024-03-01\n"
        when = profile_csv(text)["columns"][0]
        self.assertEqual(when["type"], "iso_date")
        self.assertEqual(when["min"], "2023-11-15")
        self.assertEqual(when["max"], "2024-03-01")
        self.assertEqual(when["distinct_count"], 2)

    def test_mixed_types_report_type_drift(self) -> None:
        text = "id,amount\n1,10\n2,abc\n3,12\nx,2024-01-01\n"
        report = profile_csv(text)
        amount = _column(report, "amount")
        self.assertEqual(amount["type"], "int")
        self.assertEqual(
            amount["type_counts"], {"int": 2, "iso_date": 1, "string": 1}
        )
        self.assertEqual((amount["min"], amount["max"]), (10, 12))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 3, "position": 2, "name": "amount", "expected": "int", "actual": "string"},
                {"line": 5, "position": 1, "name": "id", "expected": "int", "actual": "string"},
                {"line": 5, "position": 2, "name": "amount", "expected": "int", "actual": "iso_date"},
            ],
        )

    def test_ragged_rows_use_physical_line_numbers(self) -> None:
        text = 'a,b,c\n1,2,3\n\n4,5\n"multi\nline",7,8\n9,10,11,12\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 4, "expected": 3, "actual": 2},
                {"line": 7, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        text = "\nname,age,name,age,name\nx,1,y,2,z\n"
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "name", "line": 2, "positions": [1, 3, 5]},
                {"name": "age", "line": 2, "positions": [2, 4]},
            ],
        )
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n4,\n"
        report = profile_csv(text, high_null_threshold=0.75)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"position": 2, "name": "b", "null_rate": 0.75, "lines": [2, 3, 5]}],
        )
        self.assertEqual(profile_csv(text, high_null_threshold=0.8)["anomalies"]["high_null_columns"], [])

    def test_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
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
            [(c["type"], c["null_rate"], c["min"]) for c in report["columns"]],
            [("string", 0.0, None), ("string", 0.0, None)],
        )
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_sniffs_and_overrides_delimiter(self) -> None:
        text = "a;b\n1;2\n3;4\n"
        self.assertEqual(profile_csv(text)["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter="|")["dialect"]["delimiter"], "|")
        self.assertEqual(profile_csv("name\nalice\n")["dialect"]["delimiter"], ",")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "\N{ZERO WIDTH NO-BREAK SPACE}x,y\r\n1,a\r\n2.5,\r\nbad,b,extra\r\n"
        first = json.dumps(profile_csv(text))
        second = json.dumps(profile_csv(text))
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first)["columns"][0]["name"], "x")


if __name__ == "__main__":
    unittest.main()
