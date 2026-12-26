import json
import unittest

from repo_ready.csv_profiler_d26o8b_039 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(profile for profile in report["columns"] if profile["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = "id,price,active,label\n1,2.5,true,a\n2,3,false,b\n3,-1e2,TRUE,a\n"
        report = profile_csv(text)
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "float", "bool", "string"])
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        self.assertEqual((column(report, "price")["min"], column(report, "price")["max"]), (-100.0, 3.0))
        self.assertEqual((column(report, "active")["min"], column(report, "active")["max"]), (False, True))
        self.assertEqual(column(report, "label")["distinct_count"], 2)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n2024-02-30\n"
        report = profile_csv(text)
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": "day",
                    "index": 1,
                    "value": "2024-02-30",
                    "expected": "iso_date",
                    "actual": "string",
                }
            ],
        )

    def test_null_rates_and_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,n/a\n4,x\n"
        report = profile_csv(text)
        b = column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (3, 0.75, 1))
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "index": 2, "null_rate": 0.75}],
        )
        self.assertEqual(profile_csv(text, null_threshold=0.8)["anomalies"]["high_null_columns"], [])

    def test_all_null_column(self) -> None:
        b = column(profile_csv("a,b\n1,\n"), "b")
        self.assertEqual((b["type"], b["min"], b["max"], b["null_rate"]), ("string", None, None, 1.0))


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}, {"line": 5, "expected": 3, "actual": 4}],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id, name\n1,a,2,b\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "line": 1, "columns": [1, 3]}, {"name": "name", "line": 1, "columns": [2, 4]}],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4])

    def test_type_drift_lines_account_for_multiline_fields(self) -> None:
        text = 'n,note\n1,"two\nlines"\nx,ok\n3,ok\n'
        drift = profile_csv(text)["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["column"], d["actual"]) for d in drift], [(4, "n", "string")])

    def test_ints_do_not_drift_in_float_columns(self) -> None:
        report = profile_csv("v\n1\n2\n3.5\n")
        self.assertEqual(column(report, "v")["type"], "float")
        self.assertEqual(report["anomalies"]["type_drift"], [])


class TestDialectAndReport(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["header"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertTrue(all(issues == [] for issues in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_delimiter_detection(self) -> None:
        self.assertEqual(profile_csv("a;b;c\n1;2;3\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter=",")["header"], ["a|b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,m\n1,2024-01-01,x\n2,,y\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        self.assertEqual([c["name"] for c in json.loads(first)["columns"]], ["z", "a", "m"])


if __name__ == "__main__":
    unittest.main()
