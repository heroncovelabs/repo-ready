import json
import unittest

from repo_ready.csv_profiler_d26o8b_190 import profile_csv


def kinds(rep, t):
    return [i for i in rep["issues"] if i["type"] == t]


class TestCsvProfiler(unittest.TestCase):
    def test_empty(self):
        rep = profile_csv("")
        self.assertEqual(rep["columns"], [])
        self.assertEqual(rep["issues"], [])
        self.assertEqual(rep["row_count"], 0)

    def test_header_only(self):
        rep = profile_csv("a,b\n")
        self.assertEqual(rep["row_count"], 0)
        self.assertEqual([c["name"] for c in rep["columns"]], ["a", "b"])

    def test_mixed_types_and_drift(self):
        rep = profile_csv("n,f,b,s\n1,1.5,true,x\n2,2,false,y\nzz,3,true,x\n")
        types = [c["type"] for c in rep["columns"]]
        self.assertEqual(types, ["int", "float", "bool", "string"])
        n = rep["columns"][0]
        self.assertEqual((n["min"], n["max"]), (1, 2))
        drift = kinds(rep, "type_drift")
        self.assertEqual([(d["line"], d["column"]) for d in drift], [(4, "n")])
        self.assertEqual(rep["columns"][3]["distinct_count"], 2)

    def test_ragged(self):
        rep = profile_csv("a,b\n1,2\n3\n4,5,6\n")
        self.assertEqual([i["line"] for i in kinds(rep, "ragged_row")], [3, 4])

    def test_duplicate_headers(self):
        rep = profile_csv("a,a,b\n1,2,3\n")
        d = kinds(rep, "duplicate_header")
        self.assertEqual(len(d), 1)
        self.assertEqual((d[0]["line"], d[0]["column"]), (1, "a"))

    def test_iso_dates(self):
        rep = profile_csv("d\n2024-01-05\n2023-12-31\n2024-02-30\n")
        c = rep["columns"][0]
        self.assertEqual(c["type"], "iso_date")
        self.assertEqual((c["min"], c["max"]), ("2023-12-31", "2024-01-05"))
        self.assertEqual(kinds(rep, "type_drift")[0]["line"], 4)

    def test_nulls_and_json(self):
        rep = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(rep["columns"][1]["null_rate"], round(2 / 3, 6))
        self.assertEqual(kinds(rep, "high_null_column")[0]["column"], "b")
        self.assertEqual(json.dumps(rep), json.dumps(profile_csv("a,b\n1,\n2,\n3,x\n")))

    def test_multiline_quoted_line_numbers(self):
        rep = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual(kinds(rep, "ragged_row")[0]["line"], 4)


if __name__ == "__main__":
    unittest.main()
