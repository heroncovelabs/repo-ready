import json
import unittest

from repo_ready.csv_profiler_d24a6_057 import profile_csv


def _column(report, name):
    return next(column for column in report["columns"] if column["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "3,1.5,true,2024-02-29,beta\n"
            "1,2,False,2023-12-31,alpha\n"
            "2,-0.5e1,true,2024-01-15,beta\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [(c["name"], c["type"]) for c in report["columns"]],
            [("id", "int"), ("price", "float"), ("active", "bool"), ("joined", "iso_date"), ("label", "string")],
        )
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        self.assertEqual((_column(report, "price")["min"], _column(report, "price")["max"]), (-5.0, 2.0))
        self.assertEqual((_column(report, "active")["min"], _column(report, "active")["max"]), (False, True))
        self.assertEqual(_column(report, "label")["distinct_count"], 2)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-11-30\n2024-02-30\n2024-01-01\n"
        report = profile_csv(text)
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-11-30", "2024-03-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": "day",
                    "position": 1,
                    "value": "2024-02-30",
                    "expected": "iso_date",
                    "actual": "string",
                }
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,note\n1,a\n2,b\nmany,c\n4,d\n\n5,e\n"
        report = profile_csv(text)
        qty = _column(report, "qty")
        self.assertEqual(qty["type"], "int")
        self.assertEqual((qty["min"], qty["max"]), (1, 5))
        self.assertEqual(qty["distinct_count"], 5)
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["value"], d["actual"]) for d in drift], [(4, "many", "string")])

    def test_ints_widen_to_float_and_ties_become_string(self) -> None:
        report = profile_csv("a,b\n1,1\n2,x\n2.5,\n")
        self.assertEqual(_column(report, "a")["type"], "float")
        self.assertEqual(_column(report, "b")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        text = 'a,b,c\n1,2,3\n4,5\n"multi\nline",7,8,9\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}, {"line": 4, "expected": 3, "actual": 4}],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "line": 2, "positions": [1, 3]}, {"name": "name", "line": 2, "positions": [2, 4]}],
        )
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,NULL\n3,n/a\n4,x\n", null_threshold=0.5)
        b = _column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(report["anomalies"]["high_null_columns"], [{"column": "b", "position": 2, "null_rate": 0.75}])

    def test_semicolon_dialect_is_sniffed(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])


class TestReport(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "a,b\n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["anomalies"]["high_null_columns"], [])
        self.assertEqual(profile_csv("")["columns"], [])
        self.assertIsNone(profile_csv("")["header_line"])
        empty_column = profile_csv("a,b\n")["columns"][0]
        self.assertEqual(
            (empty_column["type"], empty_column["null_rate"], empty_column["min"]),
            ("string", 0.0, None),
        )

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,m\n1,2024-01-01,true\n,x,false\n3,2024-01-02\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual([c["name"] for c in json.loads(first)["columns"]], ["z", "a", "m"])


if __name__ == "__main__":
    unittest.main()
