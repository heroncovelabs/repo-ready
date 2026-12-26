import json
import unittest

from repo_ready.csv_profiler_d26o8a_190 import profile_csv

ANOMALY_KEYS = {"kind", "line", "column", "message"}


def kinds_and_lines(report: dict) -> list[tuple[str, int, str | None]]:
    return [(a["kind"], a["line"], a["column"]) for a in report["anomalies"]]


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_column_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,2.5,true,2024-01-31,alice\n"
            "2,3,False,2023-12-01,bob\n"
            "3,-1e2,yes,2024-02-29,carol\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["dialect"], {"delimiter": ",", "quotechar": '"'})
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])
        by_name = {c["name"]: c for c in report["columns"]}
        self.assertEqual([c["name"] for c in report["columns"]],
                         ["id", "price", "active", "joined", "name"])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])
        self.assertEqual(by_name["id"]["type"], "int")
        self.assertEqual((by_name["id"]["min"], by_name["id"]["max"]), (1, 3))
        self.assertEqual(by_name["price"]["type"], "float")
        self.assertEqual((by_name["price"]["min"], by_name["price"]["max"]), (-100.0, 3.0))
        self.assertEqual(by_name["active"]["type"], "bool")
        self.assertEqual((by_name["active"]["min"], by_name["active"]["max"]), (False, True))
        self.assertEqual(by_name["name"]["type"], "string")
        self.assertEqual((by_name["name"]["min"], by_name["name"]["max"]), ("alice", "carol"))
        self.assertEqual(by_name["name"]["distinct_count"], 3)

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-02-28\n2024-03-01\n2023-02-30\n"
        report = profile_csv(text)
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-02-28", "2024-03-01"))
        self.assertEqual(column["distinct_count"], 3)
        self.assertEqual(kinds_and_lines(report), [("type_drift", 5, "day")])
        self.assertIn("'2023-02-30' is string, expected iso_date",
                      report["anomalies"][0]["message"])

    def test_mixed_types_report_drift_rows(self) -> None:
        text = "qty,flag\n1,true\n2,no\nabc,maybe\n4,false\n5.5,true\n"
        report = profile_csv(text)
        qty, flag = report["columns"]
        self.assertEqual(qty["type"], "float")
        self.assertEqual((qty["min"], qty["max"]), (1.0, 5.5))
        self.assertEqual(flag["type"], "bool")
        self.assertEqual(kinds_and_lines(report), [
            ("type_drift", 4, "qty"),
            ("type_drift", 4, "flag"),
        ])

    def test_ragged_rows_and_null_rates(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n7,,NULL\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(kinds_and_lines(report), [
            ("ragged_row", 3, None),
            ("ragged_row", 5, None),
        ])
        self.assertEqual(report["anomalies"][0]["message"], "expected 3 fields, found 2")
        c = report["columns"][2]
        self.assertEqual((c["null_count"], c["null_rate"]), (2, 0.5))
        self.assertEqual(c["distinct_count"], 2)

    def test_high_null_column(self) -> None:
        text = "id,note\n1,\n2,n/a\n3,hello\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][1]["null_rate"], 0.666667)
        self.assertEqual(kinds_and_lines(report), [("high_null_column", 1, "note")])
        self.assertEqual(profile_csv(text, high_null_threshold=0.7)["anomalies"], [])

    def test_duplicate_headers(self) -> None:
        text = "\nx,y,x,y,x\n1,2,3,4,5\n"
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 2)
        self.assertEqual([c["name"] for c in report["columns"]], ["x", "y", "x", "y", "x"])
        self.assertEqual(kinds_and_lines(report), [
            ("duplicate_header", 2, "x"),
            ("duplicate_header", 2, "y"),
        ])
        self.assertEqual(report["anomalies"][0]["message"],
                         "header 'x' is repeated in columns 1, 3, 5")

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertIsNone(report["header_line"])
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertIsNone(report["columns"][0]["min"])
        self.assertEqual(report["anomalies"], [])

    def test_multiline_quoted_field_keeps_physical_lines(self) -> None:
        text = 'id,text\n1,"line one\nline two"\nx,ok\n'
        report = profile_csv(text)
        self.assertEqual(kinds_and_lines(report), [("type_drift", 4, "id")])

    def test_sniffs_semicolon_dialect(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a|b\n1|x\n", delimiter="|")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "a,a,b\n1,2024-01-01,x\n2,,\nz,3\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        self.assertEqual(json.loads(json.dumps(first)), first)
        for anomaly in first["anomalies"]:
            self.assertEqual(set(anomaly), ANOMALY_KEYS)
        lines = [a["line"] for a in first["anomalies"]]
        self.assertEqual(lines, sorted(lines))

    def test_rejects_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
