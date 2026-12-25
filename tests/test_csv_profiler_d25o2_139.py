import json
import unittest

from repo_ready.csv_profiler_d25o2_139 import classify_value, profile_csv, render_json


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        expected = {
            "42": "int",
            "-7": "int",
            "3.5": "float",
            "1e3": "float",
            "1e999": "string",
            "TRUE": "bool",
            "false": "bool",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "hello": "string",
            "": None,
            "  ": None,
            "NA": None,
            "null": None,
        }
        for value, kind in expected.items():
            with self.subTest(value=value):
                self.assertEqual(classify_value(value), kind)


class TestProfileTypes(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,2.5,true,2024-01-05,bob\n"
            "2,3,false,2023-12-31,alice\n"
            "3,10.25,true,2024-03-01,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["dialect"], {"delimiter": ","})
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([col["name"] for col in report["columns"]], report["header"])
        self.assertEqual(
            column(report, "id"),
            {
                "index": 1,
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
        self.assertEqual((price["type"], price["min"], price["max"]), ("float", 2.5, 10.25))
        active = column(report, "active")
        self.assertEqual((active["type"], active["distinct_count"]), ("bool", 2))
        self.assertEqual((active["min"], active["max"]), (False, True))
        name = column(report, "name")
        self.assertEqual((name["type"], name["distinct_count"]), ("string", 2))
        self.assertEqual((name["min"], name["max"]), ("alice", "bob"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-02-29\n2023-01-01\n2024-12-31\n")
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-01-01", "2024-12-31"))

    def test_invalid_iso_date_is_type_drift(self) -> None:
        report = profile_csv("day\n2024-01-01\n2024-13-01\n2024-01-02\n")
        self.assertEqual(column(report, "day")["type"], "iso_date")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 3,
                    "column": 1,
                    "name": "day",
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "2024-13-01",
                }
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "a,b\n1,x\n2,1\noops,y\n4,2\n5,3\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "a")["type"], "int")
        self.assertEqual((column(report, "a")["min"], column(report, "a")["max"]), (1, 5))
        self.assertEqual(column(report, "b")["type"], "int")
        drift = [(d["line"], d["name"], d["actual"]) for d in report["anomalies"]["type_drift"]]
        self.assertEqual(drift, [(2, "b", "string"), (4, "a", "string"), (4, "b", "string")])

    def test_tied_kinds_fall_back_to_string(self) -> None:
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(column(report, "v")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_ints_widen_to_float(self) -> None:
        report = profile_csv("v\n1\n2.5\n3\n")
        v = column(report, "v")
        self.assertEqual((v["type"], v["min"], v["max"]), ("float", 1.0, 3.0))
        self.assertEqual(report["anomalies"]["type_drift"], [])


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_with_line_numbers(self) -> None:
        text = "a,b,c\n1,2,3\n\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 4, "expected": 3, "actual": 2},
                {"line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_line_numbers_account_for_multiline_fields(self) -> None:
        text = 'a,b\n"multi\nline",1\nx,y,z\n'
        report = profile_csv(text)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 3}])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 1, "columns": [1, 3]},
                {"name": "name", "line": 1, "columns": [2, 4]},
            ],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n4,\n"
        report = profile_csv(text)
        b = column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": 2, "name": "b", "null_rate": 0.75}],
        )
        self.assertEqual(
            profile_csv(text, high_null_threshold=0.8)["anomalies"]["high_null_columns"], []
        )


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["header"], [])
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertTrue(all(not items for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["type"], "string")
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual(report["header"], ["a", "b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,when,flag\n1,2024-01-01,true\n2,,false\nx,2024-02-02\n"
        first = render_json(profile_csv(text))
        self.assertEqual(first, render_json(profile_csv(text)))
        self.assertEqual(json.loads(first), profile_csv(text))


if __name__ == "__main__":
    unittest.main()
