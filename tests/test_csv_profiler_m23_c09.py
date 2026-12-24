import json
import unittest

from repo_ready.csv_profiler_m23_c09 import classify_value, profile_csv


class TestCsvProfiler(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = "a,b,c,d,e\n1,1.5,true,2024-01-02,x\n2,2,false,2024-03-04,y\n,,,,\n"
        rep = profile_csv(text)
        cols = {c["name"]: c for c in rep["columns"]}
        self.assertEqual(
            [c["type"] for c in rep["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual(cols["a"]["min"], 1)
        self.assertEqual(cols["a"]["max"], 2)
        self.assertEqual(cols["a"]["null_count"], 1)
        self.assertEqual(cols["b"]["distinct_count"], 2)
        self.assertEqual(cols["d"]["min"], "2024-01-02")
        json.dumps(rep)

    def test_ragged_rows_line_numbers(self) -> None:
        rep = profile_csv("a,b\n1,2\n3\n4,5,6\n")
        self.assertEqual([r["line"] for r in rep["anomalies"]["ragged_rows"]], [3, 4])

    def test_duplicate_headers(self) -> None:
        rep = profile_csv("a,a,b\n1,2,3\n")
        dup = rep["anomalies"]["duplicate_headers"]
        self.assertEqual(dup[0]["name"], "a")
        self.assertEqual(dup[0]["indexes"], [0, 1])

    def test_empty_inputs(self) -> None:
        rep = profile_csv("")
        self.assertEqual(rep["row_count"], 0)
        self.assertEqual(rep["columns"], [])
        rep = profile_csv("a,b\n")
        self.assertEqual(rep["row_count"], 0)
        self.assertEqual(len(rep["columns"]), 2)

    def test_iso_dates(self) -> None:
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("2024-01-01T10:00:00Z"), "iso_date")

    def test_type_drift_and_high_null(self) -> None:
        rep = profile_csv("n,m\n1,\n2,\n3,\nabc,\n5,7\n")
        drift = rep["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["column"]) for d in drift], [(5, "n")])
        self.assertEqual(rep["anomalies"]["high_null_columns"][0]["name"], "m")

    def test_deterministic(self) -> None:
        text = "a,b\n1,x\n2,y\n"
        self.assertEqual(json.dumps(profile_csv(text)), json.dumps(profile_csv(text)))


if __name__ == "__main__":
    unittest.main()
