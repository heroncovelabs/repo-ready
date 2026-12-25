import json
import unittest

from repo_ready.csv_profiler_d25o4_003 import classify_value, profile_csv, profile_csv_json


class TestCsvProfiler(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = "a,b,c,d,e\n1,1.5,true,2024-01-02,x\n3,2,false,2023-05-06,y\n"
        r = profile_csv(text)
        self.assertEqual(
            [c["type"] for c in r["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual(r["columns"][0]["min"], 1)
        self.assertEqual(r["columns"][0]["max"], 3)
        self.assertEqual(r["columns"][1]["max"], 2.0)
        self.assertEqual(r["columns"][3]["min"], "2023-05-06")
        self.assertEqual(r["columns"][4]["distinct_count"], 2)

    def test_ragged_rows_line_numbers(self) -> None:
        r = profile_csv("a,b\n1,2\n3\n4,5,6\n")
        self.assertEqual([x["line"] for x in r["anomalies"]["ragged_rows"]], [3, 4])

    def test_duplicate_headers(self) -> None:
        r = profile_csv("a,a,b\n1,2,3\n")
        d = r["anomalies"]["duplicate_headers"]
        self.assertEqual(d[0]["name"], "a")
        self.assertEqual(d[0]["columns"], [0, 1])

    def test_empty_inputs(self) -> None:
        for t in ("", "  \n\n"):
            r = profile_csv(t)
            self.assertEqual(r["columns"], [])
            self.assertEqual(r["row_count"], 0)
        r = profile_csv("a,b\n")
        self.assertEqual(len(r["columns"]), 2)
        self.assertEqual(r["columns"][0]["null_rate"], 0.0)

    def test_iso_dates(self) -> None:
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("2024-2-9"), "string")

    def test_high_null_and_type_drift(self) -> None:
        r = profile_csv("a,b\n1,\n2,\n3,x\nfoo,\n4,\n")
        self.assertEqual(r["anomalies"]["high_null_columns"][0]["name"], "b")
        drift = r["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["name"]) for d in drift], [(5, "a")])

    def test_deterministic_json(self) -> None:
        text = "a,b\n1,x\n2,y\n"
        self.assertEqual(profile_csv_json(text), profile_csv_json(text))
        json.loads(profile_csv_json(text))


if __name__ == "__main__":
    unittest.main()
