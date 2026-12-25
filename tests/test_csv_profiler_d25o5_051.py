import json
import unittest

from repo_ready.csv_profiler_d25o5_051 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


def kinds(report: dict) -> list[tuple[str, int, str | None]]:
    return [(a["kind"], a["line"], a["column"]) for a in report["anomalies"]]


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,2.5,true,2024-01-31,alice\n"
            "2,3,no,2023-12-01,bob\n"
            "3,-1e2,YES,2024-02-29,carol\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [col["name"] for col in report["columns"]],
            ["id", "price", "active", "joined", "name"],
        )
        self.assertEqual(
            [col["type"] for col in report["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual(column(report, "id")["min"], 1)
        self.assertEqual(column(report, "id")["max"], 3)
        self.assertEqual(column(report, "price")["min"], -100.0)
        self.assertEqual(column(report, "price")["max"], 3.0)
        self.assertEqual(column(report, "active")["min"], False)
        self.assertEqual(column(report, "active")["max"], True)
        self.assertEqual(column(report, "name")["min"], "alice")
        self.assertEqual(column(report, "name")["max"], "carol")
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2021-12-31\n2024-02-30\n2022-06-15\n"
        report = profile_csv(text)
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual(day["min"], "2021-12-31")
        self.assertEqual(day["max"], "2024-03-01")
        self.assertEqual(kinds(report), [("type_drift", 4, "day")])
        self.assertIn("2024-02-30", report["anomalies"][0]["message"])

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,label\n1,a\n2,b\nmany,c\n4.5,d\n"
        report = profile_csv(text)
        qty = column(report, "qty")
        self.assertEqual(qty["type"], "float")
        self.assertEqual((qty["min"], qty["max"]), (1.0, 4.5))
        self.assertEqual(qty["distinct_count"], 4)
        self.assertEqual(kinds(report), [("type_drift", 4, "qty")])

    def test_nulls_and_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n,x\n4,null\n"
        report = profile_csv(text)
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"]), (1, 0.25))
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(b["distinct_count"], 1)
        self.assertEqual(kinds(report), [("high_null", 1, "b")])
        self.assertEqual(report["anomalies"][0]["null_lines"], [2, 3, 5])
        stricter = profile_csv(text, null_threshold=0.2)
        self.assertEqual(
            kinds(stricter), [("high_null", 1, "a"), ("high_null", 1, "b")]
        )

    def test_all_null_column_is_string(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        b = column(report, "b")
        self.assertEqual(b["type"], "string")
        self.assertIsNone(b["min"])
        self.assertIsNone(b["max"])
        self.assertEqual(b["null_rate"], 1.0)

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(kinds(report), [("ragged_row", 3, None), ("ragged_row", 5, None)])
        self.assertEqual(
            report["anomalies"][0]["message"], "expected 3 fields, found 2"
        )
        self.assertEqual(column(report, "c")["null_count"], 1)
        self.assertEqual(report["row_count"], 3)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,id\n1,a,2,b,3\n")
        self.assertEqual(
            kinds(report),
            [
                ("duplicate_header", 1, "id"),
                ("duplicate_header", 1, "name"),
                ("duplicate_header", 1, "id"),
            ],
        )
        self.assertEqual(
            [col["position"] for col in report["columns"]], [1, 2, 3, 4, 5]
        )
        self.assertEqual([col["max"] for col in report["columns"]], [1, "a", 2, "b", 3])

    def test_line_numbers_follow_blank_lines_and_multiline_fields(self) -> None:
        text = '\nn,note\n1,"two\nlines"\n\nx,ok\n3,fine,extra\n'
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            kinds(report), [("type_drift", 6, "n"), ("ragged_row", 7, None)]
        )

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            [(col["type"], col["null_rate"]) for col in report["columns"]],
            [("string", 0.0), ("string", 0.0)],
        )
        self.assertEqual(report["anomalies"], [])

    def test_detects_delimiter(self) -> None:
        report = profile_csv("a;b;c\n1;2,5;x\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(column(report, "b")["type"], "string")
        tabbed = profile_csv("a\tb\r\n1\t2\r\n")
        self.assertEqual(tabbed["dialect"]["delimiter"], "\t")
        self.assertEqual(column(tabbed, "b")["max"], 2)
        explicit = profile_csv("a|b\n1|2\n", delimiter=",")
        self.assertEqual(len(explicit["columns"]), 1)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,id,v\n1,2,x\n3\n4,5,2024-01-01\n,,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first), profile_csv(text))


if __name__ == "__main__":
    unittest.main()
