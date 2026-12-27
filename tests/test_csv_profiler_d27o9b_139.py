import json
import unittest

from repo_ready.csv_profiler_d27o9b_139 import profile_csv


def column(report, name):
    return next(col for col in report["columns"] if col["name"] == name)


def kinds(report, kind):
    return [item for item in report["anomalies"] if item["kind"] == kind]


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "3,1.5,true,2024-01-31,b\n"
            "1,2,FALSE,2023-12-01,a\n"
            "2,-0.5,true,2024-02-29,a\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["header"], ["id", "price", "active", "joined", "label"])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [col["type"] for col in report["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        self.assertEqual((column(report, "price")["min"], column(report, "price")["max"]), (-0.5, 2.0))
        self.assertEqual((column(report, "active")["min"], column(report, "active")["max"]), (False, True))
        self.assertEqual(column(report, "label")["distinct_count"], 2)
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-11-15\n2024-02-30\n")
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-11-15", "2024-03-01"))
        drift = kinds(report, "type_drift")
        self.assertEqual([(item["line"], item["column"]) for item in drift], [(4, 1)])

    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "qty,note\n1,x\n2,y\nabc,z\n4,true\n"
        report = profile_csv(text)
        qty = column(report, "qty")
        self.assertEqual(qty["type"], "int")
        self.assertEqual((qty["min"], qty["max"]), (1, 4))
        self.assertEqual(qty["distinct_count"], 4)
        self.assertEqual(column(report, "note")["type"], "string")
        drift = kinds(report, "type_drift")
        self.assertEqual([(item["line"], item["name"]) for item in drift], [(4, "qty")])

    def test_null_rates_and_high_null(self) -> None:
        text = "a,b\n1,\n2,NULL\n,n/a\n4,5\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "a")["null_rate"], 0.25)
        self.assertEqual(column(report, "b")["null_count"], 3)
        self.assertEqual(column(report, "b")["null_rate"], 0.75)
        high = kinds(report, "high_null")
        self.assertEqual([(item["name"], item["line"]) for item in high], [("b", None)])
        self.assertEqual(kinds(profile_csv(text, null_threshold=0.8), "high_null"), [])

    def test_ragged_rows_use_physical_lines(self) -> None:
        text = 'a,b\n\n1,2\n"multi\nline",2,3\n4\n'
        report = profile_csv(text)
        ragged = kinds(report, "ragged_row")
        self.assertEqual([item["line"] for item in ragged], [4, 6])
        self.assertEqual(column(report, "b")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,id\n1,a,2,b,3\n")
        dupes = kinds(report, "duplicate_header")
        self.assertEqual(
            [(item["line"], item["column"], item["name"]) for item in dupes],
            [(2, 3, "id"), (2, 4, "name"), (2, 5, "id")],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [1, 2, 3, 4, 5])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["header"], [])
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            column(report, "a"),
            {"index": 1, "name": "a", "type": "string", "null_count": 0,
             "null_rate": 0.0, "distinct_count": 0, "min": None, "max": None},
        )

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["header"], ["a", "b"])
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter="|")["header"], ["a", "b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "x,x,y\n1,2\n1.5,a,2024-01-01,9\n,,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        lines = [item["line"] for item in profile_csv(text)["anomalies"]]
        self.assertEqual(lines, sorted(lines, key=lambda line: (line is not None, line or 0)))


if __name__ == "__main__":
    unittest.main()
