import json
import unittest

from repo_ready.csv_profiler_d24a6_169 import profile_csv, profile_csv_json


def col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestCsvProfiler(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = "i,f,b,s\n1,1.5,true,x\n2,2,false,y\n3,,true,x\n"
        r = profile_csv(text)
        self.assertEqual([c["type"] for c in r["columns"]], ["int", "float", "bool", "string"])
        self.assertEqual(col(r, "i")["min"], "1")
        self.assertEqual(col(r, "i")["max"], "3")
        self.assertEqual(col(r, "f")["null_count"], 1)
        self.assertEqual(col(r, "s")["distinct_count"], 2)
        self.assertEqual(r["row_count"], 3)

    def test_iso_dates(self) -> None:
        r = profile_csv("d\n2024-03-01\n2023-12-31\n2024-01-15\n")
        c = col(r, "d")
        self.assertEqual(c["type"], "iso_date")
        self.assertEqual((c["min"], c["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(r["anomalies"]["type_drift"], [])

    def test_ragged_rows_line_numbers(self) -> None:
        r = profile_csv("a,b\n1,2\n3\n4,5,6\n7,8\n")
        self.assertEqual(
            r["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 2, "actual": 1},
                {"line": 4, "expected": 2, "actual": 3},
            ],
        )

    def test_duplicate_headers(self) -> None:
        r = profile_csv("a,b,a\n1,2,3\n")
        self.assertEqual(
            r["anomalies"]["duplicate_headers"],
            [{"name": "a", "columns": [0, 2], "line": 1}],
        )
        self.assertEqual(len(r["columns"]), 3)

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            r = profile_csv(text)
            self.assertEqual(r["columns"], [])
            self.assertEqual(r["row_count"], 0)
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(col(r, "a")["null_rate"], 0.0)
        self.assertIsNone(col(r, "a")["min"])

    def test_high_null_and_type_drift(self) -> None:
        r = profile_csv("n,m\n1,\n2,\n3,\nabc,x\n5,\n")
        self.assertEqual([h["name"] for h in r["anomalies"]["high_null_columns"]], ["m"])
        drift = r["anomalies"]["type_drift"]
        self.assertEqual(len(drift), 1)
        self.assertEqual((drift[0]["line"], drift[0]["name"], drift[0]["actual"]), (5, "n", "string"))

    def test_quoted_multiline_line_numbers(self) -> None:
        r = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual(r["anomalies"]["ragged_rows"][0]["line"], 4)

    def test_delimiter_and_determinism(self) -> None:
        text = "a;b\n1;2\n3;4\n"
        r = profile_csv(text)
        self.assertEqual(r["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv_json(text), profile_csv_json(text))
        self.assertEqual(json.loads(profile_csv_json(text)), r)


if __name__ == "__main__":
    unittest.main()
