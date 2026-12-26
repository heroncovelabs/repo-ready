import json
import unittest

from repo_ready.csv_profiler_d26o7a_115 import classify, profile_csv


class TestCsvProfiler(unittest.TestCase):
    def test_mixed_types(self) -> None:
        r = profile_csv("a,b,c,d,e\n1,1.5,true,2024-01-02,x\n2,2,false,2024-02-03,y\n")
        types = [c["type"] for c in r["columns"]]
        self.assertEqual(types, ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual(r["columns"][0]["min"], 1)
        self.assertEqual(r["columns"][0]["max"], 2)
        self.assertEqual(r["columns"][1]["max"], 2.0)
        self.assertEqual(r["columns"][4]["distinct_count"], 2)
        json.dumps(r)

    def test_ragged_rows_line_numbers(self) -> None:
        r = profile_csv("a,b\n1,2\n3\n4,5,6\n")
        ragged = [(x["line"], x["actual"]) for x in r["anomalies"] if x["type"] == "ragged_row"]
        self.assertEqual(ragged, [(3, 1), (4, 3)])

    def test_duplicate_headers(self) -> None:
        r = profile_csv("a,b,a\n1,2,3\n")
        dups = [x for x in r["anomalies"] if x["type"] == "duplicate_header"]
        self.assertEqual(len(dups), 1)
        self.assertEqual(dups[0]["line"], 1)
        self.assertEqual(dups[0]["index"], 2)

    def test_empty_inputs(self) -> None:
        for text in ("", "   \n\n"):
            r = profile_csv(text)
            self.assertEqual(r["columns"], [])
            self.assertEqual(r["row_count"], 0)
        r = profile_csv("a,b\n")
        self.assertEqual(len(r["columns"]), 2)
        self.assertEqual(r["columns"][0]["null_rate"], 0.0)

    def test_iso_dates(self) -> None:
        self.assertEqual(classify("2024-02-29"), "iso_date")
        self.assertEqual(classify("2023-02-29"), "string")
        r = profile_csv("d\n2024-03-01\n2023-12-31\n")
        self.assertEqual(r["columns"][0]["min"], "2023-12-31")

    def test_high_null_and_drift(self) -> None:
        r = profile_csv("a,b\n1,\n2,\nx,5\n4,\n")
        kinds = {(x["type"], x.get("line")) for x in r["anomalies"]}
        self.assertIn(("type_drift", 4), kinds)
        self.assertIn(("high_null", None), kinds)

    def test_deterministic(self) -> None:
        t = "a;b\n1;2\n3;x\n"
        self.assertEqual(profile_csv(t), profile_csv(t))
        self.assertEqual(profile_csv(t)["dialect"]["delimiter"], ";")


if __name__ == "__main__":
    unittest.main()
