import json
import unittest

from repo_ready.csv_profiler_d25o2_178 import profile_csv


def column(report, name):
    return next(col for col in report["columns"] if col["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_mixed_types_are_inferred_per_column(self) -> None:
        report = profile_csv(
            "id,price,active,label\n"
            "1,2.5,true,alpha\n"
            "2,3,no,beta\n"
            "3,-1e2,YES,alpha\n"
        )
        self.assertEqual(
            [(c["name"], c["type"]) for c in report["columns"]],
            [("id", "int"), ("price", "float"), ("active", "bool"), ("label", "string")],
        )
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        price = column(report, "price")
        self.assertEqual((price["min"], price["max"]), (-100.0, 3))
        active = column(report, "active")
        self.assertEqual((active["min"], active["max"]), (False, True))
        label = column(report, "label")
        self.assertEqual(label["distinct_count"], 2)
        self.assertEqual((label["min"], label["max"]), ("alpha", "beta"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv(
            "when,note\n2024-03-01,a\n2023-12-31,b\n2024-02-30,c\n"
        )
        when = column(report, "when")
        self.assertEqual(when["type"], "iso_date")
        self.assertEqual((when["min"], when["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "index": 1,
                    "name": "when",
                    "value": "2024-02-30",
                    "expected": "iso_date",
                    "found": "string",
                }
            ],
        )

    def test_null_rates_and_distinct_counts(self) -> None:
        report = profile_csv("a,b\n1,\n1,NULL\n2,n/a\n,x\n")
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"], a["distinct_count"]), (1, 0.25, 2))
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (3, 0.75, 1))
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"index": 2, "name": "b", "null_rate": 0.75}],
        )

    def test_all_null_column_has_no_bounds(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        b = column(report, "b")
        self.assertEqual((b["type"], b["min"], b["max"], b["null_rate"]), ("string", None, None, 1.0))


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_report_exact_lines(self) -> None:
        report = profile_csv("a,b\n1,2\n\n3\n4,5,6\n7,8\n")
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 4, "expected": 2, "found": 1},
                {"line": 5, "expected": 2, "found": 3},
            ],
        )
        self.assertEqual(column(report, "b")["null_count"], 1)

    def test_multiline_quoted_field_keeps_start_line(self) -> None:
        report = profile_csv('id,text\n1,"two\nlines"\nx,ok\n')
        self.assertEqual(
            [(d["line"], d["value"]) for d in report["anomalies"]["type_drift"]],
            [(4, "x")],
        )

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,other\n1,a,2,b,c\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 2, "name": "id", "indexes": [1, 3]},
                {"line": 2, "name": "name", "indexes": [2, 4]},
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_type_drift_rows(self) -> None:
        report = profile_csv("n,flag\n1,true\n2,false\nthree,maybe\n4,true\n")
        self.assertEqual(
            [(d["line"], d["name"], d["expected"], d["found"]) for d in report["anomalies"]["type_drift"]],
            [(4, "n", "int", "string"), (4, "flag", "bool", "string")],
        )
        self.assertEqual(column(report, "n")["max"], 4)


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertTrue(all(v == [] for v in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_delimiter_detection(self) -> None:
        report = profile_csv("a;b;c\n1;2;3\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(len(report["columns"]), 3)
        tab = profile_csv("a,b\n1,2\n", delimiter="\t")
        self.assertEqual([c["name"] for c in tab["columns"]], ["a,b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "d,x,y\n2024-01-01,1,a\n2024-01-02,1.5,\nbad,z,b\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual([c["name"] for c in json.loads(first)["columns"]], ["d", "x", "y"])


if __name__ == "__main__":
    unittest.main()
