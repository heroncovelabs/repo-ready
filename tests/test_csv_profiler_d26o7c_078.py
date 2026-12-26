import json
import unittest

from repo_ready.csv_profiler_d26o7c_078 import classify_value, profile_csv


def of_type(report, kind):
    return [a for a in report["anomalies"] if a["type"] == kind]


class TestProfiler(unittest.TestCase):
    def test_mixed_types(self) -> None:
        r = profile_csv("a,b,c,d,e\n1,1.5,true,x,2024-01-02\n2,2,false,y,2023-05-06\n")
        self.assertEqual(
            [c["type"] for c in r["columns"]], ["int", "float", "bool", "string", "iso_date"]
        )
        self.assertEqual((r["columns"][0]["min"], r["columns"][0]["max"]), (1, 2))
        self.assertEqual(r["columns"][4]["min"], "2023-05-06")
        self.assertEqual(r["columns"][3]["distinct_count"], 2)
        json.dumps(r)

    def test_type_drift_line_numbers(self) -> None:
        r = profile_csv("n\n1\n2\noops\n4\n")
        self.assertEqual(
            [(d["line"], d["actual"]) for d in of_type(r, "type_drift")], [(4, "string")]
        )

    def test_ragged_rows(self) -> None:
        r = profile_csv("a,b\n1,2\n3\n4,5,6\n")
        self.assertEqual(
            [(a["line"], a["actual"]) for a in of_type(r, "ragged_row")], [(3, 1), (4, 3)]
        )

    def test_duplicate_headers(self) -> None:
        r = profile_csv("a,b,a\n1,2,3\n")
        dup = of_type(r, "duplicate_header")
        self.assertEqual(len(dup), 1)
        self.assertEqual((dup[0]["line"], dup[0]["column"], dup[0]["first_index"]), (1, 2, 0))

    def test_high_null(self) -> None:
        r = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual([a["name"] for a in of_type(r, "high_null")], ["b"])
        self.assertAlmostEqual(r["columns"][1]["null_rate"], 0.666667)

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            r = profile_csv(text)
            self.assertEqual(r["columns"], [])
            self.assertEqual(r["anomalies"], [])
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(r["columns"][0]["type"], "string")

    def test_iso_dates(self) -> None:
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2024-02-30"), "string")
        self.assertEqual(classify_value("2024-01-01T10:00:00Z"), "iso_date")

    def test_deterministic_and_delimiter(self) -> None:
        text = "a;b\n1;2\n3;4\n"
        self.assertEqual(profile_csv(text), profile_csv(text))
        self.assertEqual(profile_csv(text)["delimiter"], ";")

    def test_multiline_field_line_numbers(self) -> None:
        r = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual([a["line"] for a in of_type(r, "ragged_row")], [4])


if __name__ == "__main__":
    unittest.main()
