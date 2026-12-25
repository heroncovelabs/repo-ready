import json
import unittest

from repo_ready.csv_profiler_d24e1_109 import infer_cell_type, profile_csv


def col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestCellTypes(unittest.TestCase):
    def test_types(self) -> None:
        self.assertEqual(infer_cell_type("12"), "int")
        self.assertEqual(infer_cell_type("-1.5"), "float")
        self.assertEqual(infer_cell_type("TRUE"), "bool")
        self.assertEqual(infer_cell_type("2024-02-29"), "iso_date")
        self.assertEqual(infer_cell_type("2023-02-29"), "string")
        self.assertEqual(infer_cell_type("abc"), "string")
        self.assertIsNone(infer_cell_type("  "))


class TestProfile(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = "a,b,c,d\n1,1.5,true,x\n2,2,false,y\n3,,true,x\n"
        r = profile_csv(text)
        self.assertEqual([c["name"] for c in r["columns"]], list("abcd"))
        self.assertEqual(col(r, "a")["type"], "int")
        self.assertEqual(col(r, "b")["type"], "float")
        self.assertEqual(col(r, "b")["null_rate"], round(1 / 3, 6))
        self.assertEqual(col(r, "b")["min"], 1.5)
        self.assertEqual(col(r, "c")["type"], "bool")
        self.assertEqual(col(r, "d")["distinct_count"], 2)
        self.assertEqual((col(r, "a")["min"], col(r, "a")["max"]), (1, 3))
        json.dumps(r)

    def test_ragged_rows_line_numbers(self) -> None:
        r = profile_csv("a,b\n1,2\n3\n4,5,6\n7,8\n")
        self.assertEqual([x["line"] for x in r["anomalies"]["ragged_rows"]], [3, 4])

    def test_multiline_quoted_line_numbers(self) -> None:
        r = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual([x["line"] for x in r["anomalies"]["ragged_rows"]], [4])

    def test_duplicate_headers(self) -> None:
        r = profile_csv("a,b,a\n1,2,3\n")
        dup = r["anomalies"]["duplicate_headers"]
        self.assertEqual(dup, [{"name": "a", "indexes": [0, 2], "line": 1}])
        self.assertEqual(len(r["columns"]), 3)

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            r = profile_csv(text)
            self.assertEqual(r["columns"], [])
            self.assertEqual(r["row_count"], 0)
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(col(r, "a")["type"], "string")

    def test_iso_dates(self) -> None:
        r = profile_csv("d\n2024-01-05\n2023-12-31\n2024-13-01\n")
        self.assertEqual(col(r, "d")["type"], "iso_date")
        self.assertEqual(col(r, "d")["min"], "2023-12-31")
        drift = r["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["actual"]) for d in drift], [(4, "string")])

    def test_high_null_and_drift(self) -> None:
        r = profile_csv("a,b\n1,\n2,\n3,\nx,7\n")
        high = r["anomalies"]["high_null_columns"]
        self.assertEqual([h["column"] for h in high], ["b"])
        drift = r["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["column"]) for d in drift], [(5, "a")])

    def test_deterministic(self) -> None:
        text = "a,b\n1,x\n2,y\n"
        self.assertEqual(json.dumps(profile_csv(text)), json.dumps(profile_csv(text)))


if __name__ == "__main__":
    unittest.main()
