import json
import unittest

from repo_ready.csv_profiler_d25o6b_163 import profile_csv


def _kinds(report: dict) -> list[tuple[str, int | None, int | None]]:
    return [(a["kind"], a["line"], a["column"]) for a in report["anomalies"]]


class TestProfileCsv(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "1,2.5,true,2024-01-31,b\n"
            "3,10,no,2023-12-01,a\n"
            "2,,YES,2024-02-29,c\n"
        )
        report = profile_csv(text)
        columns = {c["name"]: c for c in report["columns"]}
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "joined", "label"])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(columns["id"]["type"], "int")
        self.assertEqual((columns["id"]["min"], columns["id"]["max"]), (1, 3))
        self.assertEqual(columns["price"]["type"], "float")
        self.assertEqual((columns["price"]["min"], columns["price"]["max"]), (2.5, 10.0))
        self.assertEqual(columns["price"]["null_count"], 1)
        self.assertEqual(columns["price"]["null_rate"], 0.333333)
        self.assertEqual(columns["active"]["type"], "bool")
        self.assertEqual((columns["active"]["min"], columns["active"]["max"]), (False, True))
        self.assertEqual(columns["label"]["type"], "string")
        self.assertEqual((columns["label"]["min"], columns["label"]["max"]), ("a", "c"))
        self.assertEqual(columns["label"]["distinct_count"], 3)
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-05\n2023-11-30\n2024-02-30\n2024-03-05\n"
        column = profile_csv(text)["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-11-30", "2024-03-05"))
        self.assertEqual(column["distinct_count"], 3)
        self.assertEqual(column["type_counts"]["string"], 1)
        self.assertEqual(_kinds(profile_csv(text)), [("type_drift", 4, 1)])

    def test_mixed_types_report_type_drift(self) -> None:
        text = "value,flag\n1,true\n2,false\nabc,true\n4.5,maybe\n"
        report = profile_csv(text)
        value, flag = report["columns"]
        self.assertEqual(value["type"], "float")
        self.assertEqual(value["type_counts"], {"bool": 0, "int": 2, "float": 1, "iso_date": 0, "string": 1})
        self.assertEqual((value["min"], value["max"]), (1.0, 4.5))
        self.assertEqual(flag["type"], "bool")
        self.assertEqual(_kinds(report), [("type_drift", 4, 1), ("type_drift", 5, 2)])
        self.assertIn("'abc' is string, expected float", report["anomalies"][0]["message"])

    def test_ragged_rows_use_physical_line_numbers(self) -> None:
        text = 'a,b\n1,2\n\n"multi\nline",3,4\n5\n'
        report = profile_csv(text)
        self.assertEqual(
            _kinds(report), [("ragged_row", 4, None), ("type_drift", 4, 1), ("ragged_row", 6, None)]
        )
        self.assertEqual(report["anomalies"][0]["message"], "expected 2 fields, found 3")
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["columns"][1]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("x,y,x,y,x\n1,2,3,4,5\n")
        self.assertEqual(_kinds(report), [("duplicate_header", 1, 1), ("duplicate_header", 1, 2)])
        self.assertEqual(report["anomalies"][0]["name"], "x")
        self.assertIn("columns 1, 3, 5", report["anomalies"][0]["message"])
        self.assertEqual(len(report["columns"]), 5)

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,null\n4,x\n"
        report = profile_csv(text)
        self.assertEqual(_kinds(report), [("high_null", None, 2)])
        self.assertEqual(report["columns"][1]["null_rate"], 0.75)
        self.assertEqual(_kinds(profile_csv(text, null_threshold=0.8)), [])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertIsNone(report["columns"][0]["min"])
        self.assertEqual(report["anomalies"], [])

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter="|")["columns"][1]["max"], 2)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "x,x,d\n1,a,2024-01-01\n2,,bad\n3\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        self.assertEqual(json.loads(first)["columns"][2]["type"], "iso_date")


if __name__ == "__main__":
    unittest.main()
