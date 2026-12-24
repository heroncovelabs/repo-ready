import json
import unittest

from repo_ready.csv_profiler_d24a6_009 import classify, profile_csv, profile_csv_json


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestProfile(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = "i,f,b,d,s\n1,1.5,true,2024-01-02,x\n3,2,false,2023-12-31,y\n"
        r = profile_csv(text)
        self.assertEqual(
            [c["type"] for c in r["columns"]], ["int", "float", "bool", "iso_date", "string"]
        )
        self.assertEqual((_col(r, "i")["min"], _col(r, "i")["max"]), (1, 3))
        self.assertEqual((_col(r, "f")["min"], _col(r, "f")["max"]), (1.5, 2.0))
        self.assertEqual(r["row_count"], 2)
        self.assertEqual(r["anomalies"], [])

    def test_iso_dates(self) -> None:
        self.assertEqual(classify("2024-02-29"), "iso_date")
        self.assertEqual(classify("2023-02-29"), "string")
        r = profile_csv("d\n2024-02-29\n2023-02-29\n")
        self.assertEqual(_col(r, "d")["type"], "string")
        drift = [a for a in r["anomalies"] if a["type"] == "type_drift"]
        self.assertEqual(len(drift), 1)
        r = profile_csv("d\n2024-02-29\n2022-01-01\n")
        self.assertEqual(_col(r, "d")["min"], "2022-01-01")
        self.assertEqual(_col(r, "d")["max"], "2024-02-29")

    def test_ragged_rows_line_numbers(self) -> None:
        r = profile_csv("a,b\n1,2\n3\n4,5,6\n")
        ragged = [a for a in r["anomalies"] if a["type"] == "ragged_row"]
        self.assertEqual([(a["line"], a["actual"]) for a in ragged], [(3, 1), (4, 3)])

    def test_duplicate_headers(self) -> None:
        r = profile_csv("a,a,b\n1,2,3\n")
        dup = [a for a in r["anomalies"] if a["type"] == "duplicate_header"]
        self.assertEqual(len(dup), 1)
        self.assertEqual(dup[0]["columns"], [0, 1])
        self.assertEqual(dup[0]["line"], 1)

    def test_empty_inputs(self) -> None:
        for text in ("", "   \n\n"):
            r = profile_csv(text)
            self.assertEqual(r["columns"], [])
            self.assertEqual(r["row_count"], 0)
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertIsNone(_col(r, "a")["min"])

    def test_high_null_and_nulls(self) -> None:
        r = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(_col(r, "b")["null_rate"], round(2 / 3, 6))
        self.assertEqual(_col(r, "b")["distinct_count"], 1)
        flagged = [a["column"] for a in r["anomalies"] if a["type"] == "high_null_column"]
        self.assertEqual(flagged, ["b"])

    def test_type_drift_lines(self) -> None:
        r = profile_csv("n\n1\n2\n3\nabc\n5\n")
        drift = [a for a in r["anomalies"] if a["type"] == "type_drift"]
        self.assertEqual([(a["line"], a["actual"]) for a in drift], [(5, "string")])

    def test_multiline_quoted_line_numbers(self) -> None:
        r = profile_csv('a,b\n"x\ny",1\n2\n')
        ragged = [a for a in r["anomalies"] if a["type"] == "ragged_row"]
        self.assertEqual(ragged[0]["line"], 4)

    def test_deterministic_json(self) -> None:
        text = "a;b\n1;x\n2;y\n"
        r = profile_csv(text)
        self.assertEqual(r["dialect"]["delimiter"], ";")
        self.assertEqual(json.loads(json.dumps(r)), r)
        self.assertEqual(profile_csv_json(text), profile_csv_json(text))


if __name__ == "__main__":
    unittest.main()
