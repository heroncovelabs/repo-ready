import json
import unittest

from repo_ready.csv_profiler_d25o5_115 import profile_csv


def kinds(rep, kind):
    return [a for a in rep["anomalies"] if a["kind"] == kind]


class TestCsvProfiler(unittest.TestCase):
    def test_empty(self):
        for t in ("", "\n\n"):
            r = profile_csv(t)
            self.assertEqual(r["columns"], [])
            self.assertEqual(r["anomalies"], [])
            self.assertEqual(r["row_count"], 0)

    def test_mixed_types(self):
        r = profile_csv("a,b,c,d\n1,1.5,true,x\n2,2,false,y\n,3,true,x\n")
        types = [c["type"] for c in r["columns"]]
        self.assertEqual(types, ["int", "float", "bool", "string"])
        a = r["columns"][0]
        self.assertEqual((a["min"], a["max"], a["null_count"]), (1, 2, 1))
        self.assertEqual(r["columns"][3]["distinct_count"], 2)
        self.assertEqual(r["columns"][1]["max"], 3.0)
        json.dumps(r)
        self.assertEqual(r, profile_csv("a,b,c,d\n1,1.5,true,x\n2,2,false,y\n,3,true,x\n"))

    def test_type_drift_line(self):
        r = profile_csv("a\n1\n2\noops\n4\n")
        d = kinds(r, "type_drift")
        self.assertEqual([x["line"] for x in d], [4])

    def test_ragged(self):
        r = profile_csv("a,b\n1,2\n3\n4,5,6\n")
        self.assertEqual([x["line"] for x in kinds(r, "ragged_row")], [3, 4])

    def test_duplicate_headers(self):
        r = profile_csv("a,a\n1,2\n")
        d = kinds(r, "duplicate_header")
        self.assertEqual(len(d), 1)
        self.assertEqual((d[0]["line"], d[0]["column"]), (1, 1))

    def test_high_null(self):
        r = profile_csv("a,b\n1,\n2,\n3,x\n")
        h = kinds(r, "high_null")
        self.assertEqual(len(h), 1)
        self.assertEqual(h[0]["name"], "b")
        self.assertEqual(h[0]["lines"], [2, 3])

    def test_iso_dates(self):
        r = profile_csv("d\n2024-01-05\n2023-12-31\n2024-13-01\n")
        c = r["columns"][0]
        self.assertEqual(c["type"], "iso_date")
        self.assertEqual((c["min"], c["max"]), ("2023-12-31", "2024-01-05"))
        self.assertEqual([x["line"] for x in kinds(r, "type_drift")], [4])

    def test_multiline_quoted_line_numbers(self):
        r = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual([x["line"] for x in kinds(r, "ragged_row")], [4])

    def test_bad_args(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n", delimiter=",,")
        with self.assertRaises(ValueError):
            profile_csv("a\n", null_threshold=2)


if __name__ == "__main__":
    unittest.main()
