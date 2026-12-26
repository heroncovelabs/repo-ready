import json
import unittest

from repo_ready.csv_profiler_d26o7a_178 import (
    infer_cell_type,
    profile_csv,
    profile_csv_json,
)


def kinds(report, kind):
    return [a for a in report["anomalies"] if a["kind"] == kind]


class TestCsvProfiler(unittest.TestCase):
    def test_mixed_types(self) -> None:
        r = profile_csv("a,b,c,d,e\n1,1.5,true,x,2024-01-02\n3,2,false,y,2023-05-06\n")
        got = [(c["name"], c["type"]) for c in r["columns"]]
        self.assertEqual(
            got,
            [("a", "int"), ("b", "float"), ("c", "bool"), ("d", "string"), ("e", "iso_date")],
        )
        self.assertEqual((r["columns"][0]["min"], r["columns"][0]["max"]), (1, 3))
        self.assertEqual((r["columns"][1]["min"], r["columns"][1]["max"]), (1.5, 2.0))
        self.assertEqual(r["columns"][4]["min"], "2023-05-06")
        self.assertEqual(r["columns"][3]["distinct_count"], 2)
        self.assertEqual(r["anomalies"], [])

    def test_iso_dates(self) -> None:
        self.assertEqual(infer_cell_type("2024-02-29"), "iso_date")
        self.assertEqual(infer_cell_type("2023-02-29"), "string")
        self.assertEqual(infer_cell_type("2024-01-02T03:04:05"), "iso_date")
        self.assertIsNone(infer_cell_type(" "))

    def test_nulls_and_distinct(self) -> None:
        r = profile_csv("a\n1\n\nNULL\n1\n2\n")
        col = r["columns"][0]
        self.assertEqual(r["row_count"], 4)
        self.assertEqual(col["null_count"], 1)
        self.assertEqual(col["distinct_count"], 2)
        self.assertEqual(col["null_rate"], 0.25)

    def test_ragged_rows_line_numbers(self) -> None:
        r = profile_csv("a,b\n1,2\n3\n4,5,6\n7,8\n")
        ragged = kinds(r, "ragged_row")
        self.assertEqual([(a["line"], a["actual"]) for a in ragged], [(3, 1), (4, 3)])

    def test_duplicate_headers(self) -> None:
        r = profile_csv("a,b,a\n1,2,3\n")
        dup = kinds(r, "duplicate_header")
        self.assertEqual(len(dup), 1)
        self.assertEqual((dup[0]["line"], dup[0]["column"], dup[0]["index"]), (1, "a", 2))

    def test_high_null_and_drift(self) -> None:
        r = profile_csv("a,b\n1,\n2,\n3,\n4,x\nz,\n")
        self.assertEqual([a["column"] for a in kinds(r, "high_null_column")], ["b"])
        drift = kinds(r, "type_drift")
        self.assertEqual([(d["line"], d["actual"]) for d in drift], [(6, "string")])
        self.assertEqual(r["columns"][0]["type"], "string")

    def test_int_float_not_drift(self) -> None:
        r = profile_csv("a\n1\n2.5\n3\n")
        self.assertEqual(r["columns"][0]["type"], "float")
        self.assertEqual(kinds(r, "type_drift"), [])

    def test_quoted_multiline_line_numbers(self) -> None:
        r = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual([a["line"] for a in kinds(r, "ragged_row")], [4])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            r = profile_csv(text)
            self.assertEqual(r["columns"], [])
            self.assertEqual(r["row_count"], 0)
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertIsNone(r["columns"][0]["min"])
        self.assertEqual(r["columns"][0]["null_rate"], 0.0)

    def test_deterministic_json(self) -> None:
        text = "a,b,a\n1,x\n2,y,3\n"
        self.assertEqual(profile_csv_json(text), profile_csv_json(text))
        self.assertEqual(json.loads(profile_csv_json(text)), profile_csv(text))


if __name__ == "__main__":
    unittest.main()
