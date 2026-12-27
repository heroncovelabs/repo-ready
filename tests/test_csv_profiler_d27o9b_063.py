import json
import unittest

from repo_ready.csv_profiler_d27o9b_063 import profile_csv

REPORT_KEYS = {"dialect", "header_line", "row_count", "columns", "anomalies"}
ANOMALY_KEYS = {"duplicate_headers", "ragged_rows", "high_null_columns", "type_drift"}


def column(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_types_nulls_distinct_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "3,1.5,true,2024-03-01,bob\n"
            "1,2,no,2023-12-31,alice\n"
            "2,,YES,,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual(set(report), REPORT_KEYS)
        self.assertEqual(report["dialect"], {"delimiter": ","})
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [(c["name"], c["position"], c["type"]) for c in report["columns"]],
            [
                ("id", 1, "int"),
                ("price", 2, "float"),
                ("active", 3, "bool"),
                ("joined", 4, "iso_date"),
                ("name", 5, "string"),
            ],
        )
        ids = column(report, "id")
        self.assertEqual((ids["min"], ids["max"], ids["distinct_count"]), (1, 3, 3))
        price = column(report, "price")
        self.assertEqual((price["min"], price["max"]), (1.5, 2.0))
        self.assertEqual((price["null_count"], price["null_rate"]), (1, 1 / 3))
        active = column(report, "active")
        self.assertEqual((active["min"], active["max"]), (False, True))
        name = column(report, "name")
        self.assertEqual((name["min"], name["max"], name["distinct_count"]), ("alice", "bob", 2))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates_validated_and_bounded(self) -> None:
        text = "when\n2024-02-29\n2023-01-15\n2024-02-30\n2024-12-01\n"
        report = profile_csv(text)
        when = column(report, "when")
        self.assertEqual(when["type"], "iso_date")
        self.assertEqual((when["min"], when["max"]), ("2023-01-15", "2024-12-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": "when",
                    "position": 1,
                    "expected_type": "iso_date",
                    "actual_type": "string",
                    "value": "2024-02-30",
                }
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "a,b\n1,x\n2,y\noops,z\n4,7\n5.5,w\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "a")["type"], "float")
        self.assertEqual(column(report, "a")["max"], 5.5)
        self.assertEqual(column(report, "b")["type"], "string")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["column"], d["actual_type"]) for d in drift], [(4, "a", "string")])

    def test_ragged_rows_use_physical_line_numbers(self) -> None:
        text = 'x,y\n1,2\n\n3\n"multi\nline",5,6\n7,8\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 4, "expected_fields": 2, "actual_fields": 1},
                {"line": 5, "expected_fields": 2, "actual_fields": 3},
            ],
        )
        self.assertEqual(column(report, "y")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid, name,id,name,id\n1,a,2,b,3\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"column": "id", "line": 2, "positions": [1, 3, 5]},
                {"column": "name", "line": 2, "positions": [2, 4]},
            ],
        )
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_columns(self) -> None:
        text = "k,v\n1,NULL\n2,\n3,n/a\n4,ok\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "v", "position": 2, "null_rate": 0.75, "lines": [2, 3, 4]}],
        )
        self.assertEqual(profile_csv(text, null_threshold=0.8)["anomalies"]["high_null_columns"], [])
        with self.assertRaises(ValueError):
            profile_csv(text, null_threshold=1.5)

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["header_line"], None)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(set(report["anomalies"]), ANOMALY_KEYS)
            self.assertTrue(all(v == [] for v in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            column(report, "a"),
            {
                "name": "a",
                "position": 1,
                "type": "string",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 0,
                "min": None,
                "max": None,
            },
        )
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_sniffs_delimiter_and_accepts_override(self) -> None:
        text = "a;b\n1;2\n3;4\n"
        self.assertEqual(profile_csv(text)["dialect"], {"delimiter": ";"})
        self.assertEqual(column(profile_csv(text), "b")["type"], "int")
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter="|")["columns"][1]["max"], 2)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "n,v\n1,1e999\n2,x\n,2024-01-01\n"
        first = json.dumps(profile_csv(text), allow_nan=False)
        self.assertEqual(first, json.dumps(profile_csv(text), allow_nan=False))


if __name__ == "__main__":
    unittest.main()
