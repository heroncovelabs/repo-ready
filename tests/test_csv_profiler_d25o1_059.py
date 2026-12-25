import json
import unittest

from repo_ready.csv_profiler_d25o1_059 import infer_value_type, profile_csv, sniff_dialect


def column(report: dict, name: str) -> dict:
    return next(item for item in report["columns"] if item["name"] == name)


class TestInferValueType(unittest.TestCase):
    def test_scalar_kinds(self) -> None:
        self.assertEqual(infer_value_type("42"), "int")
        self.assertEqual(infer_value_type("-3.5e2"), "float")
        self.assertEqual(infer_value_type("TRUE"), "bool")
        self.assertEqual(infer_value_type("2024-02-29"), "iso_date")
        self.assertEqual(infer_value_type("hello"), "string")

    def test_nulls(self) -> None:
        for value in ("", "NA", "n/a", "null", "None"):
            self.assertIsNone(infer_value_type(value))

    def test_invalid_iso_date_is_string(self) -> None:
        self.assertEqual(infer_value_type("2023-02-30"), "string")


class TestProfileColumns(unittest.TestCase):
    def test_types_bounds_and_counts(self) -> None:
        text = (
            "id,price,active,joined,city\n"
            "1,9.5,true,2024-01-05,Oslo\n"
            "2,10,false,2023-12-31,Bergen\n"
            "3,,yes,2024-03-01,Oslo\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [item["name"] for item in report["columns"]],
            ["id", "price", "active", "joined", "city"],
        )

        ident = column(report, "id")
        self.assertEqual((ident["type"], ident["min"], ident["max"]), ("int", 1, 3))
        self.assertEqual(ident["distinct_count"], 3)

        price = column(report, "price")
        self.assertEqual((price["type"], price["min"], price["max"]), ("float", 9.5, 10.0))
        self.assertEqual(price["null_count"], 1)
        self.assertAlmostEqual(price["null_rate"], 0.333333)

        active = column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))

        city = column(report, "city")
        self.assertEqual((city["type"], city["distinct_count"]), ("string", 2))
        self.assertEqual((city["min"], city["max"]), ("Bergen", "Oslo"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-12-31\n2024-01-15\n")
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-03-01"))

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,note\n1,a\n2,b\nmany,c\n4,5\n"
        report = profile_csv(text)
        qty = column(report, "qty")
        self.assertEqual((qty["type"], qty["min"], qty["max"]), ("int", 1, 4))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": 0,
                    "name": "qty",
                    "expected": "int",
                    "actual": "string",
                    "value": "many",
                },
                {
                    "line": 5,
                    "column": 1,
                    "name": "note",
                    "expected": "string",
                    "actual": "int",
                    "value": "5",
                },
            ],
        )

    def test_int_and_float_widen_without_drift(self) -> None:
        report = profile_csv("x\n1\n2.5\n3\n")
        self.assertEqual(column(report, "x")["type"], "float")
        self.assertEqual(report["anomalies"]["type_drift"], [])


class TestAnomalies(unittest.TestCase):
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

    def test_line_numbers_skip_blank_and_multiline_rows(self) -> None:
        text = 'a,b\n\n"multi\nline",1\n2\n'
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 5, "expected": 2, "actual": 1}])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 1, "columns": [0, 2]},
                {"name": "name", "line": 1, "columns": [1, 3]},
            ],
        )
        self.assertEqual(len(report["columns"]), 5)

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n4,\n"
        report = profile_csv(text, null_threshold=0.75)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": 1, "name": "b", "null_rate": 0.75}],
        )
        self.assertEqual(profile_csv(text, null_threshold=0.8)["anomalies"]["high_null_columns"], [])


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertTrue(all(not items for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_sniffs_semicolon_dialect(self) -> None:
        self.assertEqual(sniff_dialect("a;b\n1;2\n")["delimiter"], ";")
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(column(report, "b")["max"], 4)

    def test_explicit_delimiter_overrides_sniffing(self) -> None:
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual([item["name"] for item in report["columns"]], ["a", "b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,id,when\n1,x,2024-01-01\n2\nz,y,never\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
