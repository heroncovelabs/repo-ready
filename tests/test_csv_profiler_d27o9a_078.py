import json
import unittest

from repo_ready.csv_profiler_d27o9a_078 import profile_csv


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "3,1.5,true,2024-02-29,beta\n"
            "1,2,false,2023-01-15,alpha\n"
            "2,-0.25,TRUE,2024-12-31,gamma\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [(c["name"], c["type"]) for c in report["columns"]],
            [
                ("id", "int"),
                ("price", "float"),
                ("active", "bool"),
                ("joined", "iso_date"),
                ("label", "string"),
            ],
        )
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        self.assertEqual(
            (_column(report, "price")["min"], _column(report, "price")["max"]), (-0.25, 2.0)
        )
        self.assertEqual(
            (_column(report, "active")["min"], _column(report, "active")["max"]), (False, True)
        )
        self.assertEqual(_column(report, "active")["distinct_count"], 3)
        self.assertEqual(
            (_column(report, "label")["min"], _column(report, "label")["max"]), ("alpha", "gamma")
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-01-02\n2023-12-31\n\n2024-02-30\n"
        report = profile_csv(text)
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-01-02"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 5,
                    "column": "day",
                    "position": 1,
                    "value": "2024-02-30",
                    "expected": "iso_date",
                    "actual": "string",
                }
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,code\n1,a\n2.5,b\nmany,7\n4,c\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "qty")["type"], "float")
        self.assertEqual(_column(report, "qty")["min"], 1.0)
        self.assertEqual(_column(report, "qty")["max"], 4.0)
        self.assertEqual(_column(report, "code")["type"], "string")
        self.assertEqual(
            [(d["line"], d["column"], d["actual"]) for d in report["anomalies"]["type_drift"]],
            [(4, "qty", "string")],
        )

    def test_nulls_and_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n,x\n4,null\n"
        report = profile_csv(text, high_null_threshold=0.5)
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"]), (1, 0.25))
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(b["distinct_count"], 1)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "position": 2, "null_rate": 0.75, "lines": [2, 3, 5]}],
        )


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_use_physical_lines(self) -> None:
        text = 'a,b,c\n1,2,3\n4,5\n"multi\nline",8,9\n6,7,8,9\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 6, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 2)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 2, "positions": [1, 3]},
                {"name": "name", "line": 2, "positions": [2, 4]},
            ],
        )
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4, 5])


class TestEdgeCasesAndDeterminism(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertTrue(all(not items for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            report["columns"][0],
            {
                "position": 1,
                "name": "a",
                "type": "string",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 0,
                "min": None,
                "max": None,
            },
        )
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_delimiter_detection(self) -> None:
        self.assertEqual(profile_csv("a;b;c\n1;2;3\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter=",")["dialect"]["delimiter"], ",")

    def test_report_is_deterministic_json(self) -> None:
        text = "z,a,a\n1,x,2024-01-01\n2,,\nq,y\n"
        first = json.dumps(profile_csv(text))
        second = json.dumps(profile_csv(text))
        self.assertEqual(first, second)
        self.assertEqual([c["name"] for c in json.loads(first)["columns"]], ["z", "a", "a"])


if __name__ == "__main__":
    unittest.main()
