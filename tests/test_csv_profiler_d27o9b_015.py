import json
import unittest

from repo_ready.csv_profiler_d27o9b_015 import profile_csv

COLUMN_KEYS = {"name", "position", "type", "null_count", "null_rate", "distinct_count", "min", "max"}
ANOMALY_KEYS = {"kind", "line", "column", "position", "message"}


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


def kinds_and_lines(report: dict) -> list[tuple[str, int | None]]:
    return [(a["kind"], a["line"]) for a in report["anomalies"]]


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "3,1.5,true,2024-02-29,bob\n"
            "1,-2,FALSE,2023-12-31,alice\n"
            "2,1e3,true,2024-01-01,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual([col["name"] for col in report["columns"]], ["id", "price", "active", "joined", "name"])
        self.assertEqual([col["position"] for col in report["columns"]], [1, 2, 3, 4, 5])
        for col in report["columns"]:
            self.assertEqual(set(col), COLUMN_KEYS)
        self.assertEqual(
            {col["name"]: col["type"] for col in report["columns"]},
            {"id": "int", "price": "float", "active": "bool", "joined": "iso_date", "name": "string"},
        )
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        self.assertEqual((column(report, "price")["min"], column(report, "price")["max"]), (-2.0, 1000.0))
        self.assertEqual((column(report, "active")["min"], column(report, "active")["max"]), (False, True))
        self.assertEqual(column(report, "name")["distinct_count"], 2)
        self.assertEqual((column(report, "name")["min"], column(report, "name")["max"]), ("alice", "bob"))
        self.assertEqual(report["anomalies"], [])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["header_line"], 1)

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-01-15\n2024-02-30\n"
        report = profile_csv(text)
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-01-15", "2024-03-01"))
        self.assertEqual(kinds_and_lines(report), [("type_drift", 4)])
        self.assertIn("'2024-02-30' is string", report["anomalies"][0]["message"])

    def test_mixed_types_report_drift_rows(self) -> None:
        text = "a,b,c\n1,2,x\n2,2.5,y\nthree,3,1\n4,,z\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "a")["type"], "int")
        self.assertEqual(column(report, "b")["type"], "float")
        self.assertEqual(column(report, "c")["type"], "string")
        self.assertEqual((column(report, "a")["min"], column(report, "a")["max"]), (1, 4))
        drift = report["anomalies"]
        self.assertEqual(len(drift), 1)
        self.assertEqual(set(drift[0]), ANOMALY_KEYS)
        self.assertEqual(
            {key: drift[0][key] for key in ("kind", "line", "column", "position")},
            {"kind": "type_drift", "line": 4, "column": "a", "position": 1},
        )

    def test_ragged_rows_use_physical_line_numbers(self) -> None:
        text = 'a,b\n1,2\n\n3\n"9\n",5,6\n7,8\n'
        report = profile_csv(text)
        self.assertEqual(kinds_and_lines(report), [("ragged_row", 4), ("ragged_row", 5)])
        self.assertEqual(report["anomalies"][0]["message"], "expected 2 fields, found 1")
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(column(report, "b")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id, name\n1,a,2,b\n")
        dups = [a for a in report["anomalies"] if a["kind"] == "duplicate_header"]
        self.assertEqual([(a["line"], a["column"], a["position"]) for a in dups], [(2, "id", 3), (2, "name", 4)])
        self.assertEqual(report["header_line"], 2)
        self.assertEqual([col["position"] for col in report["columns"]], [1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,NA\n3,null\n4,5\n", null_threshold=0.5)
        b = column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (3, 0.75, 1))
        self.assertEqual(kinds_and_lines(report), [("high_null", None)])
        self.assertEqual(report["anomalies"][0]["column"], "b")

    def test_anomalies_sorted_with_column_level_last(self) -> None:
        text = "a,a,c\n1,,\nx,,,9\n"
        report = profile_csv(text)
        self.assertEqual(
            kinds_and_lines(report),
            [("duplicate_header", 1), ("ragged_row", 3), ("high_null", None), ("high_null", None)],
        )
        self.assertEqual([a["position"] for a in report["anomalies"] if a["kind"] == "high_null"], [2, 3])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], [])
                self.assertEqual((report["header_line"], report["row_count"]), (None, 0))

    def test_header_only_and_all_null_column(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a"), {
            "name": "a", "position": 1, "type": "string", "null_count": 0,
            "null_rate": 0.0, "distinct_count": 0, "min": None, "max": None,
        })
        self.assertEqual(report["anomalies"], [])

    def test_detects_delimiter(self) -> None:
        self.assertEqual(profile_csv("a;b;c\n1;2;3\n")["dialect"], {"delimiter": ";", "quotechar": '"'})
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv('"x;y",z\n1,2\n')["dialect"]["delimiter"], ",")
        self.assertEqual(profile_csv("single\n1\n")["dialect"]["delimiter"], ",")
        self.assertEqual(profile_csv("a|b\n", delimiter=",")["columns"][0]["name"], "a|b")

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "\N{BYTE ORDER MARK}a,b,b\r\n1,true\r\nx,false,2024-01-01,9\r\n"
        first = profile_csv(text)
        self.assertEqual(first["columns"][0]["name"], "a")
        encoded = json.dumps(first, sort_keys=True)
        self.assertEqual(encoded, json.dumps(profile_csv(text), sort_keys=True))
        self.assertEqual(json.loads(encoded), first)


if __name__ == "__main__":
    unittest.main()
