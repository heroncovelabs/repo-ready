import json
import unittest

from repo_ready.csv_profiler_m23_d09 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


def kinds(report: dict) -> list[tuple[str, int, int | None]]:
    return [(a["kind"], a["line"], a["column"]) for a in report["anomalies"]]


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,9.5,true,2024-01-31,alice\n"
            "2,10,false,2023-12-01,bob\n"
            "3,,yes,2024-02-29,\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["dialect"], {"delimiter": ","})
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "joined", "name"])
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
        self.assertEqual((price["type"], price["min"], price["max"]), ("float", 9.5, 10.0))
        self.assertEqual((price["null_count"], price["null_rate"]), (1, 0.333333))
        active = column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        self.assertEqual(column(report, "name")["type"], "string")
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-02-28\n2024-13-01\n"
        report = profile_csv(text)
        day = column(report, "day")
        self.assertEqual((day["type"], day["min"], day["max"]), ("iso_date", "2023-02-28", "2024-03-01"))
        self.assertEqual(kinds(report), [("type_drift", 4, 1)])
        self.assertIn("'2024-13-01' is string", report["anomalies"][0]["message"])

    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "n,flag\n1,true\n2,false\nthree,true\n4,7\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(column(report, "n")["max"], 4)
        self.assertEqual(column(report, "flag")["type"], "bool")
        self.assertEqual(kinds(report), [("type_drift", 4, 1), ("type_drift", 5, 2)])

    def test_ragged_rows_use_physical_line_numbers(self) -> None:
        text = 'a,b\nx,2\n  \n"y\nz",3,4\nw\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(kinds(report), [("ragged_row", 4, None), ("ragged_row", 6, None)])
        self.assertEqual(report["anomalies"][0]["message"], "expected 2 fields, found 3")
        self.assertEqual(column(report, "b")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("a,b,a,a\n1,2,3,4\n")
        self.assertEqual(kinds(report), [("duplicate_header", 1, 3), ("duplicate_header", 1, 4)])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4])
        self.assertEqual(column(report, "a")["min"], 1)

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(kinds(report), [("high_null_column", 1, 2)])
        self.assertEqual(column(report, "b")["null_rate"], 0.666667)
        self.assertEqual(profile_csv(text, high_null_threshold=0.7)["anomalies"], [])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   "):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["header_line"], None)
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("\na,b\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(column(report, "a")["type"], "string")
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["anomalies"], [])

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual(column(report, "b")["max"], 4)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "a,a,c\n1,2024-01-01,x\n2.5,,y,z\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))


if __name__ == "__main__":
    unittest.main()
