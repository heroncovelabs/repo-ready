import json
import unittest

from repo_ready.csv_profiler_d25o1_195 import profile_csv, profile_to_json


def kinds(report, kind):
    return [a for a in report["anomalies"] if a["type"] == kind]


class TestCsvProfiler(unittest.TestCase):
    def test_mixed_types(self) -> None:
        r = profile_csv("a,b,c,d,e\n1,1.5,true,2024-01-02,x\n2,2,false,2024-02-03,y\n")
        self.assertEqual(
            [c["type"] for c in r["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual(r["columns"][0]["min"], 1)
        self.assertEqual(r["columns"][1]["max"], 2.0)
        self.assertEqual(r["columns"][3]["min"], "2024-01-02")
        self.assertEqual(r["row_count"], 2)

    def test_type_drift_line(self) -> None:
        r = profile_csv("n\n1\n2\n3\nabc\n")
        d = kinds(r, "type_drift")
        self.assertEqual(len(d), 1)
        self.assertEqual(d[0]["line"], 5)

    def test_ragged_rows(self) -> None:
        r = profile_csv("a,b\n1,2\n3\n4,5,6\n")
        self.assertEqual([a["line"] for a in kinds(r, "ragged_row")], [3, 4])

    def test_duplicate_headers(self) -> None:
        r = profile_csv("a,a,b\n1,2,3\n")
        d = kinds(r, "duplicate_header")
        self.assertEqual(len(d), 1)
        self.assertEqual(d[0]["line"], 1)

    def test_empty_inputs(self) -> None:
        for text in ("", "  \n"):
            r = profile_csv(text)
            self.assertEqual(r["columns"], [])
            self.assertEqual(r["anomalies"], [])
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(len(r["columns"]), 2)

    def test_iso_dates(self) -> None:
        r = profile_csv("d\n2024-01-01\n2023-12-31\n")
        self.assertEqual(r["columns"][0]["type"], "iso_date")
        self.assertEqual(r["columns"][0]["max"], "2024-01-01")
        r = profile_csv("d\n2024-01-01\n2024-13-01\n")
        self.assertEqual(r["columns"][0]["type"], "string")

    def test_high_null_and_distinct(self) -> None:
        r = profile_csv("a,b\n1,\n1,\n2,x\n")
        self.assertEqual(r["columns"][0]["distinct_count"], 2)
        self.assertEqual(r["columns"][1]["null_count"], 2)
        self.assertEqual(kinds(r, "high_null_column")[0]["column"], "b")

    def test_deterministic_json(self) -> None:
        text = "a,b\n1,x\n2\n"
        self.assertEqual(profile_to_json(text), profile_to_json(text))
        json.dumps(profile_csv(text))


if __name__ == "__main__":
    unittest.main()
