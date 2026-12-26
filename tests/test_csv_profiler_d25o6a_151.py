import json
import unittest

from repo_ready.csv_profiler_d25o6a_151 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "3,1.5,true,2024-02-29,beta\n"
            "1,2,no,2023-12-31,alpha\n"
            "2,-0.25,Yes,2024-01-15,gamma\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [col["type"] for col in report["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        self.assertEqual(
            (column(report, "price")["min"], column(report, "price")["max"]), (-0.25, 2.0)
        )
        self.assertEqual(
            (column(report, "active")["min"], column(report, "active")["max"]), (False, True)
        )
        self.assertEqual(column(report, "label")["min"], "alpha")
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-01-09\n2024-02-30\n\n2024-03-01\n"
        report = profile_csv(text)
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-01-09", "2024-03-01"))
        self.assertEqual(day["distinct_count"], 3)
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "position": 1,
                    "name": "day",
                    "expected": "iso_date",
                    "found": "string",
                    "value": "2024-02-30",
                }
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,note\n1,a\n2,b\nmany,c\n4,\n5.5,NULL\n"
        report = profile_csv(text)
        qty = column(report, "qty")
        self.assertEqual(qty["type"], "float")
        self.assertEqual((qty["min"], qty["max"]), (1.0, 5.5))
        self.assertEqual(
            [(d["line"], d["found"], d["value"]) for d in report["anomalies"]["type_drift"]],
            [(4, "string", "many")],
        )
        note = column(report, "note")
        self.assertEqual(note["null_count"], 2)
        self.assertEqual(note["null_rate"], 0.4)

    def test_ragged_rows(self) -> None:
        text = 'a,b,c\n1,2,3\n4,5\n"multi\nline",7,8,9\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "found": 2},
                {"line": 4, "expected": 3, "found": 4},
            ],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,id\n1,x,2,y,3\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 1, "position": 3, "name": "id", "first_position": 1},
                {"line": 1, "position": 4, "name": "name", "first_position": 2},
                {"line": 1, "position": 5, "name": "id", "first_position": 1},
            ],
        )
        self.assertEqual([col["position"] for col in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,n/a\n3,x\n"
        report = profile_csv(text, high_null_threshold=0.6)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"position": 2, "name": "b", "null_rate": 0.666667}],
        )

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertTrue(all(not items for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["type"], "string")
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_sniffs_delimiter_and_is_deterministic(self) -> None:
        text = "x;y\r\n1;2\r\n3;4\r\n"
        first = profile_csv(text)
        self.assertEqual(first["dialect"]["delimiter"], ";")
        self.assertEqual(first["header"], ["x", "y"])
        self.assertEqual(json.dumps(first), json.dumps(profile_csv(text)))
        self.assertEqual(profile_csv(text, delimiter=",")["header"], ["x;y"])


if __name__ == "__main__":
    unittest.main()
