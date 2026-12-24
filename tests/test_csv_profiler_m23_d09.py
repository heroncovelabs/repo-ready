import json
import unittest

from repo_ready.csv_profiler_m23_d09 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "3,1.5,true,2024-01-31,b\n"
            "1,2,False,2023-12-01,a\n"
            "2,-0.5,true,2024-02-29,a\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [col["type"] for col in report["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        price = column(report, "price")
        self.assertEqual((price["min"], price["max"]), (-0.5, 2.0))
        active = column(report, "active")
        self.assertEqual((active["min"], active["max"]), (False, True))
        label = column(report, "label")
        self.assertEqual(label["distinct_count"], 2)
        self.assertEqual((label["min"], label["max"]), ("a", "b"))
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-02-29\n2022-11-05\n2024-01-15\n"
        report = profile_csv(text)
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2022-11-05", "2024-03-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 3,
                    "column": "day",
                    "index": 0,
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "2023-02-29",
                }
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,note\n1,x\n2,y\nabc,z\n4,true\n5,w\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "qty")["type"], "int")
        self.assertEqual(column(report, "note")["type"], "string")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["column"], d["actual"]) for d in drift], [(4, "qty", "string")])

    def test_mixed_without_majority_is_string(self) -> None:
        report = profile_csv("v\n1\nx\n2024-01-01\ntrue\n")
        self.assertEqual(column(report, "v")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_ints_widen_to_float(self) -> None:
        report = profile_csv("v\n1\n2.5\n3\n")
        v = column(report, "v")
        self.assertEqual(v["type"], "float")
        self.assertEqual((v["min"], v["max"]), (1.0, 3.0))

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
        self.assertEqual(report["row_count"], 3)

    def test_multiline_field_reports_start_line(self) -> None:
        text = 'a,b\n1,"two\nlines"\n3\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}]
        )

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 1, "name": "id", "indexes": [0, 2]},
                {"line": 1, "name": "name", "indexes": [1, 3]},
            ],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,null\n4,5\n"
        report = profile_csv(text)
        b = column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"index": 1, "name": "b", "null_rate": 0.75}],
        )
        strict = profile_csv(text, high_null_threshold=0.8)
        self.assertEqual(strict["anomalies"]["high_null_columns"], [])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "  \n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertTrue(all(not items for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["column_count"], 2)
        a = column(report, "a")
        self.assertEqual((a["type"], a["null_rate"], a["min"]), ("string", 0.0, None))
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(column(report, "a")["type"], "int")
        explicit = profile_csv("a|b\n1|x\n", delimiter="|")
        self.assertEqual(explicit["column_count"], 2)

    def test_report_is_deterministic_json(self) -> None:
        text = "b,a,b\n1,2024-01-01,x\nfoo,,y,z\n2,2024-02-01\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual([c["name"] for c in json.loads(first)["columns"]], ["b", "a", "b"])


if __name__ == "__main__":
    unittest.main()
