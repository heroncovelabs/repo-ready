import json
import unittest

from repo_ready.csv_profiler_d25o3_151 import profile_csv


def _kinds(report):
    return [(a["kind"], a["line"], a["column"]) for a in report["anomalies"]]


class TestColumnProfiles(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,score,active,joined,name\n"
            "3,1.5,true,2024-02-29,bob\n"
            "1,2,no,2023-12-31,alice\n"
            "2,-0.5,YES,2024-01-15,carol\n"
        )
        report = profile_csv(text)
        by_name = {c["name"]: c for c in report["columns"]}
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "score", "active", "joined", "name"])
        self.assertEqual(
            {name: c["type"] for name, c in by_name.items()},
            {"id": "int", "score": "float", "active": "bool", "joined": "iso_date", "name": "string"},
        )
        self.assertEqual((by_name["id"]["min"], by_name["id"]["max"]), (1, 3))
        self.assertEqual((by_name["score"]["min"], by_name["score"]["max"]), (-0.5, 2.0))
        self.assertEqual((by_name["active"]["min"], by_name["active"]["max"]), (False, True))
        self.assertEqual((by_name["joined"]["min"], by_name["joined"]["max"]), ("2023-12-31", "2024-02-29"))
        self.assertEqual((by_name["name"]["min"], by_name["name"]["max"]), ("alice", "carol"))
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])

    def test_invalid_iso_date_is_string(self) -> None:
        report = profile_csv("d\n2023-02-30\n2023-13-01\n")
        self.assertEqual(report["columns"][0]["type"], "string")

    def test_null_rate_and_distinct_count(self) -> None:
        report = profile_csv("a,b\nx,1\n,1\nNULL,2\nx,n/a\n")
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"], a["distinct_count"]), (2, 0.5, 1))
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (1, 0.25, 2))


class TestAnomalies(unittest.TestCase):
    def test_mixed_types_report_type_drift(self) -> None:
        text = "n,when\n1,2024-01-01\n2,2024-01-02\noops,soon\n4,2024-01-04\n"
        report = profile_csv(text)
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "iso_date"])
        self.assertEqual(_kinds(report), [("type_drift", 4, 0), ("type_drift", 4, 1)])
        self.assertEqual((report["columns"][0]["min"], report["columns"][0]["max"]), (1, 4))

    def test_int_and_float_mix_is_float_without_drift(self) -> None:
        report = profile_csv("v\n1\n2.5\n3\n")
        self.assertEqual(report["columns"][0]["type"], "float")
        self.assertEqual(report["columns"][0]["max"], 3.0)
        self.assertEqual(report["anomalies"], [])

    def test_ragged_rows_use_physical_lines(self) -> None:
        text = 'a,b\nx,2\n\ny\n"multi\nline",4,5\nz,7\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(_kinds(report), [("ragged_row", 4, None), ("ragged_row", 5, None)])
        self.assertEqual(report["columns"][1]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,id\n1,a,2,b,3\n")
        self.assertEqual(
            _kinds(report),
            [("duplicate_header", 1, 2), ("duplicate_header", 1, 3), ("duplicate_header", 1, 4)],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_column(self) -> None:
        text = "\nkeep,sparse\n1,\n2,\n3,x\n"
        report = profile_csv(text, high_null_threshold=0.5)
        self.assertEqual(_kinds(report), [("high_null", 2, 1)])
        self.assertEqual(report["columns"][1]["null_rate"], 0.666667)


class TestInputsAndOutput(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            report["columns"][0],
            {"index": 0, "name": "a", "type": "string", "null_count": 0, "null_rate": 0.0,
             "distinct_count": 0, "min": None, "max": None},
        )

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])

    def test_report_is_deterministic_json(self) -> None:
        text = "x,x,d\n1,a,2024-05-01\n2.5\nzz,,2024-05-02\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        self.assertEqual(json.loads(first), profile_csv(text))


if __name__ == "__main__":
    unittest.main()
