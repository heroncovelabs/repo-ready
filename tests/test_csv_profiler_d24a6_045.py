import json
import unittest

from repo_ready.csv_profiler_d24a6_045 import profile_csv


class TestCsvProfiler(unittest.TestCase):
    def test_mixed_types_and_drift(self) -> None:
        r = profile_csv("a,b,c\n1,x,true\n2.5,y,false\nabc,z,true\n4,w,\n")
        cols = {c["name"]: c for c in r["columns"]}
        self.assertEqual(cols["a"]["type"], "float")
        self.assertEqual(cols["b"]["type"], "string")
        self.assertEqual(cols["c"]["type"], "bool")
        self.assertEqual(cols["c"]["null_count"], 1)
        self.assertEqual(cols["a"]["min"], 1.0)
        self.assertEqual(cols["a"]["max"], 4.0)
        d = r["anomalies"]["type_drift_rows"]
        self.assertEqual([(x["line"], x["column"]) for x in d], [(4, "a")])
        json.dumps(r)

    def test_ragged(self) -> None:
        r = profile_csv("a,b\n1,2\n3\n4,5,6\n")
        self.assertEqual([x["line"] for x in r["anomalies"]["ragged_rows"]], [3, 4])

    def test_duplicate_headers(self) -> None:
        r = profile_csv("a,a,b\n1,2,3\n")
        self.assertEqual(r["anomalies"]["duplicate_headers"][0]["indexes"], [0, 1])

    def test_empty(self) -> None:
        r = profile_csv("")
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["row_count"], 0)
        r = profile_csv("a,b\n")
        self.assertEqual(len(r["columns"]), 2)
        self.assertIsNone(r["columns"][0]["min"])

    def test_iso_dates(self) -> None:
        r = profile_csv("d\n2024-01-05\n2023-12-31\n2024-13-01\n")
        c = r["columns"][0]
        self.assertEqual(c["type"], "iso_date")
        self.assertEqual(c["min"], "2023-12-31")
        self.assertEqual(r["anomalies"]["type_drift_rows"][0]["line"], 4)

    def test_high_null(self) -> None:
        r = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual([h["name"] for h in r["anomalies"]["high_null_columns"]], ["b"])

    def test_multiline_line_numbers(self) -> None:
        r = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual(r["anomalies"]["ragged_rows"][0]["line"], 4)

    def test_deterministic(self) -> None:
        t = "a,b\n1,2\n"
        self.assertEqual(json.dumps(profile_csv(t)), json.dumps(profile_csv(t)))


if __name__ == "__main__":
    unittest.main()
