import json
import unittest

from repo_ready.csv_profiler_m23_a09 import classify_value, profile_csv


def column(report: dict, name: str) -> dict:
    return next(profile for profile in report["columns"] if profile["name"] == name)


class ClassifyValueTestCase(unittest.TestCase):
    def test_kinds(self) -> None:
        cases = {
            "42": "int",
            "-7": "int",
            "3.5": "float",
            "1e3": "float",
            ".5": "float",
            "TRUE": "bool",
            "false": "bool",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "2024-1-05": "string",
            "nan": "string",
            "1e999": "string",
            "hello": "string",
        }
        for raw, kind in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(classify_value(raw), kind)

    def test_nulls(self) -> None:
        for raw in ("", "  ", "NA", "n/a", "NULL", "None"):
            with self.subTest(raw=raw):
                self.assertIsNone(classify_value(raw))


class ProfileCsvTestCase(unittest.TestCase):
    def test_basic_types_and_bounds(self) -> None:
        text = "id,price,active,joined,name\n1,2.5,true,2024-01-03,bob\n2,3,false,2023-12-31,al\n3,,true,2024-06-01,bob\n"
        report = profile_csv(text)

        self.assertEqual(report["dialect"], {"delimiter": ","})
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "joined", "name"])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])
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
        self.assertEqual((price["type"], price["min"], price["max"]), ("float", 2.5, 3.0))
        self.assertEqual((price["null_count"], price["null_rate"]), (1, 0.333333))
        active = column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"], active["distinct_count"]), ("bool", False, True, 2))
        name = column(report, "name")
        self.assertEqual((name["type"], name["min"], name["max"], name["distinct_count"]), ("string", "al", "bob", 2))
        self.assertEqual(report["anomalies"]["type_drift"], [])
        self.assertEqual(report["anomalies"]["ragged_rows"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-11-15\n2024-02-29\n")
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-11-15", "2024-03-01"))

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,label\n1,a\n2,b\noops,c\n4,d\n2024-01-01,e\n"
        report = profile_csv(text)

        self.assertEqual(column(report, "qty")["type"], "int")
        self.assertEqual((column(report, "qty")["min"], column(report, "qty")["max"]), (1, 4))
        self.assertEqual(column(report, "qty")["distinct_count"], 5)
        drift = report["anomalies"]["type_drift"]
        self.assertEqual(
            drift,
            [
                {"line": 4, "column": 1, "name": "qty", "value": "oops", "expected": "int", "actual": "string"},
                {"line": 6, "column": 1, "name": "qty", "value": "2024-01-01", "expected": "int", "actual": "iso_date"},
            ],
        )

    def test_int_and_float_mix_is_float_without_drift(self) -> None:
        report = profile_csv("x\n1\n2.5\n-3\n")
        x = column(report, "x")
        self.assertEqual((x["type"], x["min"], x["max"]), ("float", -3.0, 2.5))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_tie_prefers_string(self) -> None:
        report = profile_csv("x\n1\nabc\n")
        self.assertEqual(column(report, "x")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n10,11,12\n"
        report = profile_csv(text)

        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}, {"line": 4, "expected": 3, "actual": 4}],
        )
        c = column(report, "c")
        self.assertEqual((c["null_count"], c["min"], c["max"]), (1, 3, 12))
        self.assertEqual(report["column_count"], 3)

    def test_line_numbers_account_for_blank_and_multiline_records(self) -> None:
        text = '\nname,n\n"multi\nline",1\n\nx,2\ny\n'
        report = profile_csv(text)

        self.assertEqual(report["header_line"], 2)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 7, "expected": 2, "actual": 1}])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,c\n")

        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "columns": [1, 3], "line": 1}, {"name": "name", "columns": [2, 4], "line": 1}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id", "name", "x"])
        self.assertEqual([c["min"] for c in report["columns"]], [1, "a", 2, "b", "c"])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n4,null\n"
        report = profile_csv(text)

        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": 2, "name": "b", "null_rate": 0.75, "lines": [2, 3, 5]}],
        )
        self.assertEqual(profile_csv(text, null_threshold=0.8)["anomalies"]["high_null_columns"], [])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertIsNone(report["header_line"])
                self.assertEqual((report["row_count"], report["column_count"], report["columns"]), (0, 0, []))
                self.assertTrue(all(issues == [] for issues in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        a = column(report, "a")
        self.assertEqual((a["type"], a["null_rate"], a["min"], a["max"]), ("string", 0.0, None, None))
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_delimiter_detection_and_override(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n3;4\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_crlf_and_quoted_delimiters(self) -> None:
        report = profile_csv('a,b\r\n"x,y",1\r\nz,2\r\n')
        self.assertEqual(report["anomalies"]["ragged_rows"], [])
        self.assertEqual(column(report, "a")["min"], "x,y")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "a,b,a\n1,x,2024-01-01\nq,,\n3,y\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n")
        with self.assertRaises(ValueError):
            profile_csv("a\n", null_threshold=1.5)
        with self.assertRaises(TypeError):
            profile_csv("a\n", null_threshold=True)
        with self.assertRaises(ValueError):
            profile_csv("a\n", delimiter=";;")


if __name__ == "__main__":
    unittest.main()
