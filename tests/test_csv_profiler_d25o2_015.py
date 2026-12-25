import json
import unittest

from repo_ready.csv_profiler_d25o2_015 import classify_value, profile_csv


class TestCsvProfiler(unittest.TestCase):
    def test_mixed_types(self) -> None:
        r = profile_csv(
            "a,b,c,d,e\n1,1.5,true,2024-01-02,x\n2,2,false,2024-02-03,y\n,,,,x\n"
        )
        types = [c["type"] for c in r["columns"]]
        self.assertEqual(types, ["int", "float", "bool", "iso_date", "string"])
        a = r["columns"][0]
        self.assertEqual((a["min"], a["max"], a["null_count"]), (1, 2, 1))
        self.assertAlmostEqual(a["null_rate"], 0.333333)
        self.assertEqual(r["columns"][4]["distinct_count"], 2)
        self.assertEqual(r["columns"][3]["min"], "2024-01-02")

    def test_ragged_rows(self) -> None:
        r = profile_csv("a,b\n1,2\n3\n4,5,6\n")
        self.assertEqual(
            r["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 2, "actual": 1},
                {"line": 4, "expected": 2, "actual": 3},
            ],
        )

    def test_duplicate_headers(self) -> None:
        r = profile_csv("a,b,a\n1,2,3\n")
        self.assertEqual(r["anomalies"]["duplicate_headers"][0]["indexes"], [0, 2])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            r = profile_csv(text)
            self.assertEqual(r["columns"], [])
            self.assertEqual(r["row_count"], 0)
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(len(r["columns"]), 2)

    def test_iso_dates(self) -> None:
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        r = profile_csv("d\n2024-01-01\n2023-12-31\nnot\n2024-05-05\n")
        self.assertEqual(r["columns"][0]["type"], "string")
        drift = r["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["actual"]) for d in drift], [(4, "string")])

    def test_high_null_and_multiline_field(self) -> None:
        r = profile_csv('a,b\n"x\ny",\n2,\n3,1\n')
        names = [h["name"] for h in r["anomalies"]["high_null_columns"]]
        self.assertEqual(names, ["b"])
        self.assertEqual(r["row_count"], 3)

    def test_deterministic_json(self) -> None:
        text = "a,b\n1,x\n2,y\n"
        self.assertEqual(json.dumps(profile_csv(text)), json.dumps(profile_csv(text)))


if __name__ == "__main__":
    unittest.main()
