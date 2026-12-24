import json
import unittest

from repo_ready.csv_profiler_d24a6_296 import (
    infer_cell_type,
    profile_csv,
    profile_csv_json,
)


def col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestCsvProfiler(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = "a,b,c,d,e\n1,1.5,true,2024-01-02,x\n2,2,false,2024-03-04,y\n,,,,x\n"
        r = profile_csv(text)
        self.assertEqual(
            [c["type"] for c in r["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
        a = col(r, "a")
        self.assertEqual((a["min"], a["max"], a["distinct_count"]), (1, 2, 2))
        self.assertAlmostEqual(a["null_rate"], 1 / 3, places=5)
        self.assertEqual(col(r, "e")["distinct_count"], 2)
        self.assertEqual(col(r, "b")["max"], 2.0)

    def test_iso_dates(self) -> None:
        self.assertEqual(infer_cell_type("2024-02-29"), "iso_date")
        self.assertEqual(infer_cell_type("2023-02-29"), "string")
        r = profile_csv("d\n2024-05-01\n2023-01-09\n")
        d = col(r, "d")
        self.assertEqual((d["min"], d["max"]), ("2023-01-09", "2024-05-01"))

    def test_ragged_rows_line_numbers(self) -> None:
        r = profile_csv("a,b\n1,2\n3\n\n4,5,6\n")
        self.assertEqual(
            r["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 2, "actual": 1},
                {"line": 5, "expected": 2, "actual": 3},
            ],
        )

    def test_quoted_newline_keeps_line_numbers(self) -> None:
        r = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual(r["anomalies"]["ragged_rows"][0]["line"], 4)

    def test_duplicate_headers(self) -> None:
        r = profile_csv("a,b,a\n1,2,3\n")
        self.assertEqual(
            r["anomalies"]["duplicate_headers"],
            [{"name": "a", "line": 1, "columns": [0, 2]}],
        )

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            r = profile_csv(text)
            self.assertEqual(r["columns"], [])
            self.assertEqual(r["row_count"], 0)
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(col(r, "a")["null_rate"], 0.0)

    def test_high_null_and_drift(self) -> None:
        r = profile_csv("a,b\n1,\n2,\n3,x\n4,\nfoo,\n")
        self.assertEqual(r["anomalies"]["high_null_columns"][0]["column"], "b")
        drift = r["anomalies"]["type_drift_rows"]
        self.assertEqual([d["line"] for d in drift], [6])
        self.assertEqual(col(r, "a")["type"], "string")

    def test_deterministic_json(self) -> None:
        text = "a,b\n1,x\n2,y\n"
        self.assertEqual(profile_csv_json(text), profile_csv_json(text))
        json.dumps(profile_csv(text))


if __name__ == "__main__":
    unittest.main()
