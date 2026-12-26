import json
import unittest

from repo_ready.csv_profiler_d26o7c_051 import classify_value, profile_csv, sniff_dialect


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_types(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-3.5e2"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("hello"), "string")
        self.assertEqual(classify_value("nan"), "string")

    def test_nulls(self) -> None:
        for token in ("", "  ", "NA", "n/a", "NULL", "None"):
            self.assertIsNone(classify_value(token))


class TestDialect(unittest.TestCase):
    def test_semicolon_delimiter(self) -> None:
        self.assertEqual(sniff_dialect("a;b\n1;2\n3;4\n")["delimiter"], ";")

    def test_fallback_for_single_column(self) -> None:
        self.assertEqual(sniff_dialect("a\n1\n2\n"), {"delimiter": ",", "quotechar": '"'})

    def test_explicit_delimiter_overrides(self) -> None:
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report["dialect"]["delimiter"], "|")
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b"])


class TestProfile(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = (
            "id,price,active,label\n"
            "1,2.5,true,b\n"
            "2,3,false,a\n"
            "3,,yes,c\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([col["name"] for col in report["columns"]], ["id", "price", "active", "label"])
        ident = column(report, "id")
        self.assertEqual((ident["type"], ident["min"], ident["max"]), ("int", 1, 3))
        price = column(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual(price["type_counts"], {"int": 1, "float": 1})
        self.assertEqual((price["min"], price["max"]), (2.5, 3.0))
        self.assertEqual(price["null_count"], 1)
        self.assertAlmostEqual(price["null_rate"], 0.333333)
        active = column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", None, None))
        label = column(report, "label")
        self.assertEqual((label["type"], label["min"], label["max"]), ("string", "a", "c"))
        self.assertEqual(label["distinct_count"], 3)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_type_drift_line_numbers(self) -> None:
        text = "n,d\n1,2024-01-01\n2,oops\nx,2024-03-01\n4,2024-04-01\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(column(report, "d")["type"], "iso_date")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 3, "column": "d", "index": 1, "expected": "iso_date", "actual": "string"},
                {"line": 4, "column": "n", "index": 0, "expected": "int", "actual": "string"},
            ],
        )
        self.assertEqual((column(report, "n")["min"], column(report, "n")["max"]), (1, 4))

    def test_iso_date_bounds(self) -> None:
        report = profile_csv("when\n2024-05-01\n2023-12-31\n2024-01-15\n")
        when = column(report, "when")
        self.assertEqual(when["type"], "iso_date")
        self.assertEqual((when["min"], when["max"]), ("2023-12-31", "2024-05-01"))

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_line_numbers_follow_multiline_quoted_fields(self) -> None:
        text = 'a,b\n1,"two\nlines"\n3\n'
        report = profile_csv(text)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"column": "id", "indexes": [0, 2], "line": 2},
                {"column": "name", "indexes": [1, 3], "line": 2},
            ],
        )
        self.assertEqual(len(report["columns"]), 5)

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "index": 1, "null_rate": 0.666667}],
        )
        self.assertEqual(profile_csv(text, high_null_threshold=0.9)["anomalies"]["high_null_columns"], [])

    def test_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)

    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(
                report["anomalies"],
                {"duplicate_headers": [], "ragged_rows": [], "high_null_columns": [], "type_drift": []},
            )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_deterministic_and_json_serializable(self) -> None:
        text = "z,a,m\n1,x,2024-01-01\n2,,bad\n3,y\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        self.assertEqual([col["name"] for col in json.loads(first)["columns"]], ["z", "a", "m"])


if __name__ == "__main__":
    unittest.main()
