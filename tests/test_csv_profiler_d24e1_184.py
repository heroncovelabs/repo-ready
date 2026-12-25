import json
import unittest

from repo_ready.csv_profiler_d24e1_184 import infer_cell_type, profile_csv


def col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestCsvProfiler(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = "a,b,c,d,e\n1,1.5,true,2024-01-02,x\n2,2,false,2023-12-31,y\n,,,,x\n"
        r = profile_csv(text)
        self.assertEqual(
            [c["type"] for c in r["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
        a = col(r, "a")
        self.assertEqual((a["min"], a["max"], a["null_count"]), (1, 2, 1))
        self.assertAlmostEqual(a["null_rate"], 1 / 3, places=5)
        self.assertEqual(col(r, "e")["distinct_count"], 2)
        self.assertEqual(col(r, "d")["min"], "2023-12-31")
        self.assertEqual(r["row_count"], 3)

    def test_ragged_rows_line_numbers(self) -> None:
        r = profile_csv("a,b\n1,2\n3\n4,5,6\n7,8\n")
        self.assertEqual(
            [(x["line"], x["actual"]) for x in r["anomalies"]["ragged_rows"]],
            [(3, 1), (4, 3)],
        )
        self.assertEqual(col(r, "a")["max"], 7)

    def test_multiline_quoted_field_line_numbers(self) -> None:
        r = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual(r["anomalies"]["ragged_rows"][0]["line"], 4)

    def test_duplicate_headers(self) -> None:
        r = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            r["anomalies"]["duplicate_headers"],
            [{"name": "id", "columns": [1, 3], "line": 1}],
        )

    def test_empty_inputs(self) -> None:
        for text in ("", "  \n\n"):
            r = profile_csv(text)
            self.assertEqual(r["columns"], [])
            self.assertEqual(r["row_count"], 0)
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(col(r, "a")["type"], "string")
        self.assertIsNone(col(r, "a")["min"])
        with self.assertRaises(TypeError):
            profile_csv(None)  # type: ignore[arg-type]

    def test_iso_dates(self) -> None:
        self.assertEqual(infer_cell_type("2024-02-29"), "iso_date")
        self.assertEqual(infer_cell_type("2023-02-29"), "string")
        self.assertEqual(infer_cell_type("2024-2-1"), "string")
        self.assertIsNone(infer_cell_type(" "))

    def test_high_null_and_drift(self) -> None:
        r = profile_csv("n,m\n1,\n2,\n3,\nx,5\n4,\n")
        self.assertEqual(
            [h["name"] for h in r["anomalies"]["high_null_columns"]], ["m"]
        )
        drift = r["anomalies"]["type_drift"]
        self.assertEqual(len(drift), 1)
        self.assertEqual(
            (drift[0]["line"], drift[0]["actual"], drift[0]["expected"]),
            (5, "string", "int"),
        )
        self.assertEqual(col(r, "n")["type"], "string")

    def test_int_float_mix_not_drift(self) -> None:
        r = profile_csv("v\n1\n2.5\n3\n")
        self.assertEqual(col(r, "v")["type"], "float")
        self.assertEqual(r["anomalies"]["type_drift"], [])
        self.assertEqual(col(r, "v")["max"], 3)

    def test_delimiter_and_determinism(self) -> None:
        text = "a;b\n1;2\n3;4\n"
        r1, r2 = profile_csv(text), profile_csv(text)
        self.assertEqual(r1["delimiter"], ";")
        self.assertEqual(json.dumps(r1), json.dumps(r2))
        self.assertEqual(profile_csv(text, delimiter=";")["column_count"], 2)


if __name__ == "__main__":
    unittest.main()
