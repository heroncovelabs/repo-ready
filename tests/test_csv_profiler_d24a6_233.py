import json
import unittest

from repo_ready.csv_profiler_d24a6_233 import profile_csv


def _column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "3,1.5,true,2024-02-29,beta\n"
            "1,2,False,2023-01-15,alpha\n"
            "2,-0.25,TRUE,2024-12-01,beta\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [col["type"] for col in report["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        price = _column(report, "price")
        self.assertEqual((price["min"], price["max"]), (-0.25, 2.0))
        active = _column(report, "active")
        self.assertEqual((active["min"], active["max"]), (False, True))
        joined = _column(report, "joined")
        self.assertEqual((joined["min"], joined["max"]), ("2023-01-15", "2024-12-01"))
        label = _column(report, "label")
        self.assertEqual((label["min"], label["max"], label["distinct_count"]), ("alpha", "beta", 2))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_invalid_iso_date_is_string(self) -> None:
        report = profile_csv("d\n2023-02-30\n2023-13-01\n")
        self.assertEqual(_column(report, "d")["type"], "string")

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,note\n1,a\n2,b\nmany,c\n4,1\n"
        report = profile_csv(text)
        qty = _column(report, "qty")
        self.assertEqual(qty["type"], "string")
        self.assertEqual((qty["min"], qty["max"]), ("1", "many"))
        self.assertEqual(_column(report, "note")["type"], "string")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": 1,
                    "name": "qty",
                    "expected": "int",
                    "actual": "string",
                    "value": "many",
                }
            ],
        )

    def test_nulls_and_high_null_columns(self) -> None:
        text = "a,b\n1,\n,NA\n3,null\n4,7\n"
        report = profile_csv(text)
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"], a["distinct_count"]), (1, 0.25, 3))
        self.assertEqual((b["null_count"], b["null_rate"], b["type"]), (3, 0.75, "int"))
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": 2, "name": "b", "null_rate": 0.75}],
        )


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_use_physical_lines(self) -> None:
        text = 'a,b\n1,2\n\n3\n"x\ny",2,9\n5,6\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 4, "expected": 2, "actual": 1},
                {"line": 5, "expected": 2, "actual": 3},
            ],
        )
        self.assertEqual(_column(report, "b")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id, name ,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 1, "name": "id", "columns": [1, 3]},
                {"line": 1, "name": "name", "columns": [2, 4]},
            ],
        )
        self.assertEqual([col["position"] for col in report["columns"]], [1, 2, 3, 4, 5])


class TestReport(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])
            self.assertTrue(all(not items for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("\na,b\n")
        self.assertEqual(report["header_line"], 2)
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

    def test_detects_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["column_count"], 2)
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["delimiter"], ",")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,m\r\n1,2024-01-01,x\r\n2.5,bad,y\r\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        report = json.loads(first)
        self.assertEqual([col["name"] for col in report["columns"]], ["z", "a", "m"])
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 3)


if __name__ == "__main__":
    unittest.main()
