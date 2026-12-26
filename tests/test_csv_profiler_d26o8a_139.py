import json
import unittest

from repo_ready.csv_profiler_d26o8a_139 import (
    infer_value_type,
    profile_csv,
    profile_csv_json,
)


def kinds(rep, kind):
    return [a for a in rep["anomalies"] if a["kind"] == kind]


class TestProfiler(unittest.TestCase):
    def test_mixed_types(self):
        rep = profile_csv("a,b,c,d,e\n1,1.5,true,2024-01-02,x\n3,2,false,2024-02-03,y\n")
        self.assertEqual(
            [c["type"] for c in rep["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual(rep["columns"][0]["min"], "1")
        self.assertEqual(rep["columns"][1]["max"], "2")
        self.assertEqual(rep["columns"][3]["min"], "2024-01-02")
        json.dumps(rep)

    def test_type_drift_and_nulls(self):
        rep = profile_csv("a\n1\n2\nabc\n\n3\n,\n")
        d = kinds(rep, "type_drift")
        self.assertEqual([x["line"] for x in d], [4])
        col = rep["columns"][0]
        self.assertEqual(col["distinct_count"], 4)
        rep = profile_csv("a,b\n1,\n2, \n3,x\n")
        self.assertEqual(rep["columns"][1]["null_count"], 2)

    def test_ragged(self):
        rep = profile_csv("a,b\n1,2\n3\n4,5,6\n")
        self.assertEqual([x["line"] for x in kinds(rep, "ragged_row")], [3, 4])

    def test_multiline_line_numbers(self):
        rep = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual([x["line"] for x in kinds(rep, "ragged_row")], [4])

    def test_duplicate_headers(self):
        rep = profile_csv("a,b,a\n1,2,3\n")
        d = kinds(rep, "duplicate_header")
        self.assertEqual(len(d), 1)
        self.assertEqual(d[0]["line"], 1)
        self.assertEqual(d[0]["column_index"], 2)
        self.assertEqual(len(rep["columns"]), 3)

    def test_empty(self):
        for t in ("", "\n\n"):
            rep = profile_csv(t)
            self.assertEqual(rep["columns"], [])
            self.assertEqual(rep["anomalies"], [])
        rep = profile_csv("a,b\n")
        self.assertEqual(rep["row_count"], 0)
        self.assertEqual(len(rep["columns"]), 2)

    def test_high_null(self):
        rep = profile_csv("a,b\n1,\n2,\n3,x\n")
        h = kinds(rep, "high_null")
        self.assertEqual([x["column"] for x in h], ["b"])

    def test_iso_dates(self):
        self.assertEqual(infer_value_type("2024-02-29"), "iso_date")
        self.assertEqual(infer_value_type("2024-02-30"), "string")
        self.assertEqual(infer_value_type("2024-01-02T03:04:05"), "iso_date")
        self.assertEqual(infer_value_type("20240102"), "int")

    def test_deterministic(self):
        t = "a,b\n1,x\n2,\n"
        self.assertEqual(profile_csv_json(t), profile_csv_json(t))


if __name__ == "__main__":
    unittest.main()
