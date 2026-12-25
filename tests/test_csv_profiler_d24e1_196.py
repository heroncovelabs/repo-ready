import json
import unittest

from repo_ready.csv_profiler_d24e1_196 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_types_nulls_distinct_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,2.5,true,2024-01-31,bob\n"
            "2,3,False,2023-12-01,amy\n"
            "3,,yes,2024-02-29,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["dialect"], {"delimiter": ","})
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [(col["name"], col["type"]) for col in report["columns"]],
            [
                ("id", "int"),
                ("price", "float"),
                ("active", "bool"),
                ("joined", "iso_date"),
                ("name", "string"),
            ],
        )
        self.assertEqual(column(report, "id")["min"], 1)
        self.assertEqual(column(report, "id")["max"], 3)
        price = column(report, "price")
        self.assertEqual((price["min"], price["max"]), (2.5, 3.0))
        self.assertEqual(price["null_count"], 1)
        self.assertEqual(price["null_rate"], 0.333333)
        active = column(report, "active")
        self.assertEqual((active["min"], active["max"]), (False, True))
        name = column(report, "name")
        self.assertEqual(name["distinct_count"], 2)
        self.assertEqual((name["min"], name["max"]), ("amy", "bob"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates_bounds_and_invalid_dates(self) -> None:
        text = "day\n2024-03-01\n2023-02-29\n2022-11-15\n2024-01-05\n"
        report = profile_csv(text)
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2022-11-15", "2024-03-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 3,
                    "column": "day",
                    "position": 1,
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "2023-02-29",
                }
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,label\n1,a\n2,b\nmany,c\n4,7\n5,d\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "qty")["type"], "int")
        self.assertEqual(column(report, "qty")["max"], 5)
        self.assertEqual(column(report, "label")["type"], "string")
        drift = [
            (item["line"], item["column"], item["actual"])
            for item in report["anomalies"]["type_drift"]
        ]
        self.assertEqual(drift, [(4, "qty", "string"), (5, "label", "int")])

    def test_ragged_rows_use_record_start_lines(self) -> None:
        text = 'a,b,c\n1,2,3\n4,5\n\n"multi\nline",8,9,10\n7,8,9\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id, name\n1,x,2,y\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 2, "positions": [1, 3]},
                {"name": "name", "line": 2, "positions": [2, 4]},
            ],
        )
        self.assertEqual([col["position"] for col in report["columns"]], [1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b,c\n1,,\n2,NA,\n3,4,\n"
        report = profile_csv(text, high_null_threshold=0.6)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [
                {"column": "b", "position": 2, "null_rate": 0.666667},
                {"column": "c", "position": 3, "null_rate": 1.0},
            ],
        )
        c = column(report, "c")
        self.assertIsNone(c["type"])
        self.assertIsNone(c["min"])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "  \n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertIsNone(report["header_line"])
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(
                    report["anomalies"],
                    {
                        "ragged_rows": [],
                        "duplicate_headers": [],
                        "high_null_columns": [],
                        "type_drift": [],
                    },
                )

    def test_header_only_has_no_high_null(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_sniffs_semicolon_and_tab_delimiters(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n3;4\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n3\t4\n")["dialect"]["delimiter"], "\t")
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "x,y,x\n1,2024-01-01,true\n2.5,,maybe\n3,4\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first)["columns"][0]["type"], "float")


if __name__ == "__main__":
    unittest.main()
