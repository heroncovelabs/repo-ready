import json
import unittest

from repo_ready.csv_profiler_d25o2_039 import profile_csv

REPORT_KEYS = {"dialect", "header_line", "row_count", "columns", "anomalies"}
COLUMN_KEYS = {
    "index", "name", "type", "null_count", "null_rate", "distinct_count", "min", "max",
}
ANOMALY_KEYS = {"kind", "line", "column", "message"}


def column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


def kinds(report: dict) -> list[tuple[str, int | None, str | None]]:
    return [(a["kind"], a["line"], a["column"]) for a in report["anomalies"]]


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_column_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "1,2.5,true,2024-01-05,b\n"
            "2,3,False,2023-12-31,a\n"
            "3,-1e2,true,2024-02-29,c\n"
        )
        report = profile_csv(text)
        self.assertEqual(set(report), REPORT_KEYS)
        self.assertEqual(report["dialect"], {"delimiter": ","})
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [c["name"] for c in report["columns"]],
            ["id", "price", "active", "joined", "label"],
        )
        for col in report["columns"]:
            self.assertEqual(set(col), COLUMN_KEYS)
        self.assertEqual(
            column(report, "id"),
            {"index": 0, "name": "id", "type": "int", "null_count": 0,
             "null_rate": 0.0, "distinct_count": 3, "min": 1, "max": 3},
        )
        price = column(report, "price")
        self.assertEqual((price["type"], price["min"], price["max"]), ("float", -100.0, 3.0))
        active = column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        self.assertEqual(active["distinct_count"], 2)
        label = column(report, "label")
        self.assertEqual((label["type"], label["min"], label["max"]), ("string", "a", "c"))
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-11-15\n2024-02-30\n2024-03-01\n"
        report = profile_csv(text)
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-11-15", "2024-03-01"))
        self.assertEqual(day["distinct_count"], 3)
        self.assertEqual(kinds(report), [("type_drift", 4, "day")])
        self.assertIn("'2024-02-30' is string", report["anomalies"][0]["message"])

    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "n,flag\n1,true\n2,true\nabc,true\n4,7\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual((column(report, "n")["min"], column(report, "n")["max"]), (1, 4))
        self.assertEqual(column(report, "flag")["type"], "bool")
        self.assertEqual(
            kinds(report), [("type_drift", 4, "n"), ("type_drift", 5, "flag")]
        )

    def test_ints_widen_to_float_and_ties_become_string(self) -> None:
        report = profile_csv("a,b\n1,true\n2.5,7\n")
        self.assertEqual(column(report, "a")["type"], "float")
        self.assertEqual((column(report, "a")["min"], column(report, "a")["max"]), (1.0, 2.5))
        self.assertEqual(column(report, "b")["type"], "string")
        self.assertEqual(report["anomalies"], [])

    def test_ragged_rows_use_physical_line_numbers(self) -> None:
        text = 'a,b\n1,2\n\n3\n"multi\nline",5,6\n7,8\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(
            kinds(report),
            [("ragged_row", 4, None), ("ragged_row", 5, None), ("type_drift", 5, "a")],
        )
        self.assertEqual(report["anomalies"][0]["message"], "expected 2 fields, found 1")
        self.assertEqual(column(report, "b")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid, name ,id,name,id\n1,x,2,y,3\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            kinds(report),
            [("duplicate_header", 2, "id"), ("duplicate_header", 2, "name"),
             ("duplicate_header", 2, "id")],
        )
        self.assertIn("position 3 duplicates position 1", report["anomalies"][0]["message"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,n/a\n4,5\n"
        report = profile_csv(text)
        b = column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (3, 0.75, 1))
        self.assertEqual(kinds(report), [("high_null", None, "b")])
        self.assertEqual(profile_csv(text, null_threshold=0.8)["anomalies"], [])

    def test_all_null_column_has_no_type(self) -> None:
        b = column(profile_csv("a,b\n1,\n2,\n"), "b")
        self.assertEqual((b["type"], b["min"], b["max"]), (None, None, None))

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", chr(0xFEFF)):
            report = profile_csv(text)
            self.assertEqual(
                report,
                {"dialect": {"delimiter": ","}, "header_line": None, "row_count": 0,
                 "columns": [], "anomalies": []},
            )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"], [])

    def test_sniffs_and_overrides_delimiter(self) -> None:
        text = "a;b\n1;x\n2;y\n"
        self.assertEqual(profile_csv(text)["dialect"], {"delimiter": ";"})
        report = profile_csv(text, delimiter=",")
        self.assertEqual([c["name"] for c in report["columns"]], ["a;b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,id,d\n1,x,2024-01-01\n2\nz,y,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        for anomaly in profile_csv(text)["anomalies"]:
            self.assertEqual(set(anomaly), ANOMALY_KEYS)


if __name__ == "__main__":
    unittest.main()
