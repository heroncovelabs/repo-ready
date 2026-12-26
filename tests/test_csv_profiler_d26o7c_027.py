import json
import unittest

from repo_ready.csv_profiler_d26o7c_027 import classify_value, profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class ClassifyValueTestCase(unittest.TestCase):
    def test_kinds(self) -> None:
        cases = {
            "": "null",
            " NULL ": "null",
            "n/a": "null",
            "True": "bool",
            "false": "bool",
            "-12": "int",
            "3.5": "float",
            "1e3": "float",
            ".5": "float",
            "nan": "string",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "2024-1-5": "string",
            "hello": "string",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(classify_value(value), expected)


class ProfileCsvTestCase(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,born,name\n"
            "1,2.5,true,2020-01-31,bob\n"
            "2,3,false,2019-12-01,alice\n"
            "3,,TRUE,2021-06-15,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual([col["name"] for col in report["columns"]], ["id", "price", "active", "born", "name"])
        self.assertEqual([col["index"] for col in report["columns"]], [1, 2, 3, 4, 5])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)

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
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        name = column(report, "name")
        self.assertEqual((name["type"], name["distinct_count"]), ("string", 2))
        self.assertEqual((name["min"], name["max"]), ("alice", "bob"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-12-31\n2024-02-29\n")
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-03-01"))

    def test_invalid_calendar_date_is_type_drift(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-02-30\n2024-02-29\n")
        self.assertEqual(column(report, "day")["type"], "iso_date")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 3,
                    "column": "day",
                    "column_index": 1,
                    "value": "2023-02-30",
                    "expected": "iso_date",
                    "actual": "string",
                }
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,label\n1,a\n2,b\noops,c\n\n4,5\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "qty")["type"], "int")
        self.assertEqual(column(report, "qty")["max"], 4)
        self.assertEqual(column(report, "label")["type"], "string")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["column"], d["actual"]) for d in drift], [(4, "qty", "string")])

    def test_ints_widen_to_float(self) -> None:
        report = profile_csv("x\n1\n2\n3.5\n")
        x = column(report, "x")
        self.assertEqual((x["type"], x["min"], x["max"]), ("float", 1.0, 3.5))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}, {"line": 4, "expected": 3, "actual": 4}],
        )
        c = column(report, "c")
        self.assertEqual((c["null_count"], c["min"], c["max"]), (1, 3, 8))

    def test_multiline_quoted_field_uses_start_line(self) -> None:
        text = 'a,b\n"x\ny",1\n2,3,4\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 3}])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id, name\n1,a,2,b\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "columns": [1, 3], "line": 1}, {"name": "name", "columns": [2, 4], "line": 1}],
        )
        self.assertEqual(len(report["columns"]), 4)

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,NULL\n3,x\n", null_threshold=0.5)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "column_index": 2, "null_rate": 0.666667}],
        )

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["row_count"], 0)
                self.assertIsNone(report["header_line"])
                self.assertTrue(all(items == [] for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("\na,b\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(report["row_count"], 0)
        a = column(report, "a")
        self.assertEqual((a["type"], a["null_rate"], a["min"], a["max"]), ("string", 0.0, None, None))
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_dialect_sniffing_and_override(self) -> None:
        text = "a;b\n1;2\n3;4\n"
        self.assertEqual(profile_csv(text)["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        forced = profile_csv(text, delimiter=",")
        self.assertEqual(forced["column_count"], 1)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,score,day\n1,2.5,2024-01-01\n2,x,2024-01-02\n3,1\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
