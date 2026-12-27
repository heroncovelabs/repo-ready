import json
import unittest

from repo_ready.csv_profiler_d27o9a_063 import profile_csv


def _kinds(report):
    return [anomaly["kind"] for anomaly in report["anomalies"]]


class TestTypeInference(unittest.TestCase):
    def test_column_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "3,1.5,true,2024-01-31,bob\n"
            "1,2,FALSE,2023-12-01,alice\n"
            "2,-0.25,true,2024-02-29,carol\n"
        )
        report = profile_csv(text)
        columns = {column["name"]: column for column in report["columns"]}
        self.assertEqual(
            [column["type"] for column in report["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual((columns["id"]["min"], columns["id"]["max"]), (1, 3))
        self.assertEqual((columns["price"]["min"], columns["price"]["max"]), (-0.25, 2.0))
        self.assertEqual((columns["active"]["min"], columns["active"]["max"]), (False, True))
        self.assertEqual(
            (columns["joined"]["min"], columns["joined"]["max"]), ("2023-12-01", "2024-02-29")
        )
        self.assertEqual((columns["name"]["min"], columns["name"]["max"]), ("alice", "carol"))
        self.assertEqual(columns["active"]["distinct_count"], 2)
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates_must_be_valid_calendar_dates(self) -> None:
        report = profile_csv("day\n2024-02-29\n2023-02-29\n2024-01-05\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2024-01-05", "2024-02-29"))
        self.assertEqual(
            report["anomalies"],
            [
                {
                    "kind": "type_drift",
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
        text = "qty,code\n1,a\n2.5,b\nn/a,c\n4,7\n"
        report = profile_csv(text)
        qty, code = report["columns"]
        self.assertEqual(qty["type"], "float")
        self.assertEqual((qty["min"], qty["max"]), (1.0, 4.0))
        self.assertEqual(code["type"], "string")
        drift = [(a["line"], a["column"], a["actual"]) for a in report["anomalies"]]
        self.assertEqual(drift, [(4, "qty", "string"), (5, "code", "int")])

    def test_null_rates_and_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,\n3,x\n, \n"
        report = profile_csv(text, null_threshold=0.5)
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"]), (1, 0.25))
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(b["distinct_count"], 1)
        self.assertEqual(
            report["anomalies"],
            [{"kind": "high_null", "column": "b", "index": 1, "null_rate": 0.75}],
        )

    def test_all_null_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        column = report["columns"][1]
        self.assertEqual(column["type"], "string")
        self.assertEqual((column["min"], column["max"], column["null_rate"]), (None, None, 1.0))


class TestStructuralAnomalies(unittest.TestCase):
    def test_ragged_rows_use_record_start_lines(self) -> None:
        text = 'id,note\n1,"multi\nline"\n\n2\n3,x,extra\n4,y\n'
        report = profile_csv(text)
        ragged = [a for a in report["anomalies"] if a["kind"] == "ragged_row"]
        self.assertEqual(
            ragged,
            [
                {"kind": "ragged_row", "line": 5, "expected": 2, "actual": 1},
                {"kind": "ragged_row", "line": 6, "expected": 2, "actual": 3},
            ],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(report["profiled_row_count"], 2)
        self.assertEqual(report["columns"][0]["max"], 4)

    def test_drift_after_multiline_record(self) -> None:
        text = 'n,t\n1,"a\nb"\nx,c\n'
        report = profile_csv(text)
        self.assertEqual([(a["kind"], a["line"]) for a in report["anomalies"]], [("type_drift", 4)])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,id\n1,a,2,b,3\n")
        duplicates = [a for a in report["anomalies"] if a["kind"] == "duplicate_header"]
        self.assertEqual(
            duplicates,
            [
                {"kind": "duplicate_header", "line": 2, "column": "id", "index": 0, "indexes": [0, 2, 4]},
                {"kind": "duplicate_header", "line": 2, "column": "name", "index": 1, "indexes": [1, 3]},
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])
        self.assertEqual([c["max"] for c in report["columns"]], [1, "a", 2, "b", 3])


class TestReporting(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["header"], [])
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"], [])

    def test_sniffs_and_accepts_delimiters(self) -> None:
        sniffed = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(sniffed["dialect"]["delimiter"], ";")
        self.assertEqual(sniffed["header"], ["a", "b"])
        explicit = profile_csv("a|b\n1|x\n", delimiter="|")
        self.assertEqual(explicit["header"], ["a", "b"])

    def test_report_is_deterministic_and_json_serialisable(self) -> None:
        text = "id,id,v\n1,2,\n3\n4,5,x\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(
            _kinds(json.loads(first)), ["duplicate_header", "ragged_row", "high_null"]
        )


if __name__ == "__main__":
    unittest.main()
