import json
import unittest

from repo_ready.csv_profiler_m23_b09 import CsvProfileError, profile_csv


class TestCsvProfiler(unittest.TestCase):
    def test_mixed_types(self) -> None:
        r = profile_csv("a,b,c,d,e\n1,1.5,true,2024-01-02,x\n2,2,false,2024-02-30,y\n3,,true,2024-03-01,x\n")
        types = [c["type"] for c in r["columns"]]
        self.assertEqual(types, ["int", "float", "bool", "iso_date", "string"])
        a = r["columns"][0]
        self.assertEqual((a["min"], a["max"], a["distinct_count"]), (1, 3, 3))
        b = r["columns"][1]
        self.assertEqual(b["null_count"], 1)
        self.assertAlmostEqual(b["null_rate"], 0.333333)
        self.assertEqual(r["columns"][4]["distinct_count"], 2)
        drift = r["anomalies"]["type_drift_rows"]
        self.assertEqual([(d["line"], d["column"]) for d in drift], [(3, "d")])
        json.dumps(r)

    def test_iso_dates(self) -> None:
        r = profile_csv("d\n2024-01-02\n2023-12-31\n")
        c = r["columns"][0]
        self.assertEqual((c["type"], c["min"], c["max"]), ("iso_date", "2023-12-31", "2024-01-02"))

    def test_ragged(self) -> None:
        r = profile_csv("a,b\n1,2\n3\n\n4,5,6\n")
        self.assertEqual(
            [(x["line"], x["actual"]) for x in r["anomalies"]["ragged_rows"]],
            [(3, 1), (5, 3)],
        )

    def test_multiline_line_numbers(self) -> None:
        r = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual(r["anomalies"]["ragged_rows"][0]["line"], 4)

    def test_duplicate_headers(self) -> None:
        r = profile_csv("a,b,a\n1,2,3\n")
        d = r["anomalies"]["duplicate_headers"]
        self.assertEqual(d, [{"name": "a", "line": 1, "positions": [1, 3]}])

    def test_high_null(self) -> None:
        r = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual([c["name"] for c in r["anomalies"]["high_null_columns"]], ["b"])

    def test_type_drift(self) -> None:
        r = profile_csv("a\n1\n2\nabc\n4\n")
        d = r["anomalies"]["type_drift_rows"]
        self.assertEqual((d[0]["line"], d[0]["actual"]), (4, "string"))

    def test_empty(self) -> None:
        for t in ("", "\n\n"):
            r = profile_csv(t)
            self.assertEqual((r["row_count"], r["columns"]), (0, []))
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(r["columns"][0]["min"], None)

    def test_invalid_args(self) -> None:
        with self.assertRaises(CsvProfileError):
            profile_csv("a", delimiter="ab")
        with self.assertRaises(CsvProfileError):
            profile_csv("a", null_threshold=2)
        with self.assertRaises(CsvProfileError):
            profile_csv(b"a")  # type: ignore[arg-type]

    def test_deterministic(self) -> None:
        t = "a,b\n1,x\n2,y\n"
        self.assertEqual(json.dumps(profile_csv(t)), json.dumps(profile_csv(t)))


if __name__ == "__main__":
    unittest.main()
