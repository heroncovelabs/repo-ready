import json
import unittest

from repo_ready.csv_profiler_d26o7c_178 import profile_csv


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


class TestColumnProfiles(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,joined,city\n"
            "3,1.5,true,2024-01-31,Oslo\n"
            "1,2,FALSE,2023-12-01,Bergen\n"
            "2,-0.25,true,2024-02-29,Oslo\n"
        )
        report = profile_csv(text)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "joined", "city"])
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        self.assertEqual((_column(report, "price")["min"], _column(report, "price")["max"]), (-0.25, 2.0))
        self.assertEqual((_column(report, "active")["min"], _column(report, "active")["max"]), (False, True))
        self.assertEqual(_column(report, "joined")["min"], "2023-12-01")
        self.assertEqual(_column(report, "joined")["max"], "2024-02-29")
        self.assertEqual(_column(report, "city")["distinct_count"], 2)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_invalid_iso_date_is_string(self) -> None:
        report = profile_csv("d\n2024-02-30\n2024-13-01\n")
        self.assertEqual(_column(report, "d")["type"], "string")

    def test_null_rates_and_distinct_counts(self) -> None:
        report = profile_csv("a,b\n1,\n1,NA\n2,x\n,null\n")
        a = _column(report, "a")
        self.assertEqual((a["null_count"], a["null_rate"], a["distinct_count"]), (1, 0.25, 2))
        b = _column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (3, 0.75, 1))
        self.assertEqual(
            report["anomalies"]["high_null_columns"], [{"position": 2, "name": "b", "null_rate": 0.75}]
        )


class TestAnomalies(unittest.TestCase):
    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "n,flag\n1,true\n2.5,false\noops,true\n4,7\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "n")["type"], "float")
        self.assertEqual((_column(report, "n")["min"], _column(report, "n")["max"]), (1, 4))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 4, "position": 1, "name": "n", "expected": "float", "actual": "string", "value": "oops"},
                {"line": 5, "position": 2, "name": "flag", "expected": "bool", "actual": "int", "value": "7"},
            ],
        )

    def test_ragged_rows_use_physical_line_numbers(self) -> None:
        text = 'a,b,c\n1,2,3\n\n4,5\n"multi\nline",6,7,8\n9,10,11\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 4, "expected": 3, "actual": 2}, {"line": 5, "expected": 3, "actual": 4}],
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


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])
            self.assertTrue(all(items == [] for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(_column(report, "a")["null_rate"], 0.0)
        self.assertIsNone(_column(report, "a")["min"])
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_detects_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(_column(report, "b")["type"], "int")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "x,x,y\n1,2\n,b,2024-01-01\n3,4,5,6\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))


if __name__ == "__main__":
    unittest.main()
