import json
import unittest

from repo_ready.csv_profiler_d27o9a_039 import classify_value, profile_csv


class TestCsvProfiler(unittest.TestCase):
    def test_mixed_types(self) -> None:
        r = profile_csv("a,b,c,d,e\n1,1.5,true,2024-01-02,x\n2,2,false,2024-03-04,y\n")
        self.assertEqual([c["type"] for c in r["columns"]],
                         ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual(r["columns"][0]["min"], 1)
        self.assertEqual(r["columns"][1]["max"], 2.0)
        self.assertEqual(r["columns"][3]["min"], "2024-01-02")
        self.assertEqual(r["anomalies"]["type_drift_rows"], [])
        json.dumps(r)

    def test_ragged(self) -> None:
        r = profile_csv("a,b\n1,2\n3\n4,5,6\n")
        self.assertEqual([x["line"] for x in r["anomalies"]["ragged_rows"]], [3, 4])

    def test_duplicate_headers(self) -> None:
        r = profile_csv("a,a,b\n1,2,3\n")
        d = r["anomalies"]["duplicate_headers"]
        self.assertEqual(d[0]["columns"], [0, 1])

    def test_empty(self) -> None:
        r = profile_csv("")
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["row_count"], 0)
        r = profile_csv("a,b\n")
        self.assertEqual(r["columns"][0]["null_rate"], 0.0)

    def test_iso_dates(self) -> None:
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("2024-13-01"), "string")

    def test_drift_and_nulls_lines(self) -> None:
        r = profile_csv('a,b\n1,\n2,\nx,\n"4\n",\n5,z\n')
        self.assertEqual(r["anomalies"]["type_drift_rows"][0]["line"], 4)
        self.assertEqual(r["anomalies"]["high_null_columns"][0]["name"], "b")
        self.assertEqual(r["columns"][1]["distinct_count"], 1)


if __name__ == "__main__":
    unittest.main()
