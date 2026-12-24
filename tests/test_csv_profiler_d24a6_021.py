import json
import unittest

from repo_ready.csv_profiler_d24a6_021 import infer_value_type, profile_csv


class CsvProfilerTests(unittest.TestCase):
    def test_mixed_types(self):
        r = profile_csv("a,b,c,d,e\n1,1.5,true,2024-01-02,x\n3,2,false,2023-12-31,y\n")
        types = [c["type"] for c in r["columns"]]
        self.assertEqual(types, ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual(r["columns"][0]["min"], 1)
        self.assertEqual(r["columns"][0]["max"], 3)
        self.assertEqual(r["columns"][1]["max"], 2.0)
        self.assertEqual(r["columns"][3]["min"], "2023-12-31")
        self.assertEqual(r["columns"][4]["distinct_count"], 2)

    def test_ragged_rows_line_numbers(self):
        r = profile_csv("a,b\n1,2\n3\n4,5,6\n")
        self.assertEqual([x["line"] for x in r["anomalies"]["ragged_rows"]], [3, 4])

    def test_duplicate_headers(self):
        r = profile_csv("a,a,b\n1,2,3\n")
        dup = r["anomalies"]["duplicate_headers"]
        self.assertEqual(dup[0]["name"], "a")
        self.assertEqual(dup[0]["indexes"], [0, 1])

    def test_empty_inputs(self):
        for text in ("", "   \n"):
            r = profile_csv(text)
            self.assertEqual(r["columns"], [])
            self.assertEqual(r["row_count"], 0)
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(len(r["columns"]), 2)

    def test_iso_dates(self):
        self.assertEqual(infer_value_type("2024-02-29"), "iso_date")
        self.assertEqual(infer_value_type("2023-02-29"), "string")
        self.assertIsNone(infer_value_type(""))

    def test_high_null_and_drift(self):
        r = profile_csv("a,b\n1,\n2,\n3,x\nfoo,\n")
        self.assertEqual(r["anomalies"]["high_null_columns"][0]["name"], "b")
        self.assertEqual(r["anomalies"]["type_drift_rows"][0]["line"], 5)
        self.assertEqual(r["columns"][0]["type"], "string")

    def test_deterministic_json(self):
        t = "a;b\n1;2\n3;4\n"
        self.assertEqual(json.dumps(profile_csv(t)), json.dumps(profile_csv(t)))
        self.assertEqual(profile_csv(t)["dialect"]["delimiter"], ";")


if __name__ == "__main__":
    unittest.main()
