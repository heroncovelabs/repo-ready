import json
import unittest

from repo_ready.csv_profiler_d27o10c_013 import profile_csv


def kinds(report: dict) -> list[tuple[str, list[int], int | None]]:
    return [(item["kind"], item["lines"], item["index"]) for item in report["anomalies"]]


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,day,label\n"
            "3,1.5,true,2024-01-31,beta\n"
            "1,2,FALSE,2023-12-01,alpha\n"
            "2,-0.5,true,2024-02-29,beta\n"
        )
        report = profile_csv(text)
        columns = {column["name"]: column for column in report["columns"]}
        self.assertEqual([column["name"] for column in report["columns"]], ["id", "price", "active", "day", "label"])
        self.assertEqual([column["index"] for column in report["columns"]], [0, 1, 2, 3, 4])
        self.assertEqual({name: column["type"] for name, column in columns.items()},
                         {"id": "int", "price": "float", "active": "bool", "day": "iso_date", "label": "string"})
        self.assertEqual((columns["id"]["min"], columns["id"]["max"]), (1, 3))
        self.assertEqual((columns["price"]["min"], columns["price"]["max"]), (-0.5, 2.0))
        self.assertEqual((columns["active"]["min"], columns["active"]["max"]), (False, True))
        self.assertEqual((columns["day"]["min"], columns["day"]["max"]), ("2023-12-01", "2024-02-29"))
        self.assertEqual((columns["label"]["min"], columns["label"]["max"]), ("alpha", "beta"))
        self.assertEqual(columns["label"]["distinct_count"], 2)
        self.assertEqual(columns["id"]["distinct_count"], 3)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["anomalies"], [])

    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "n,flag\n1,true\n2,false\nthree,true\n4,7\n"
        report = profile_csv(text)
        self.assertEqual([column["type"] for column in report["columns"]], ["int", "bool"])
        self.assertEqual(kinds(report), [("type_drift", [4], 0), ("type_drift", [5], 1)])
        self.assertEqual(report["anomalies"][0]["message"], "value 'three' is string, column type is int")
        self.assertEqual((report["columns"][0]["min"], report["columns"][0]["max"]), (1, 4))

    def test_tied_kinds_fall_back_to_string(self) -> None:
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["anomalies"], [])

    def test_ragged_rows_use_start_line_of_record(self) -> None:
        text = 'a,b\n1,2\n\n3\n"multi\nline",5,6\n7,8\n'
        report = profile_csv(text)
        self.assertEqual(
            kinds(report),
            [("ragged_row", [4], None), ("ragged_row", [5], None), ("type_drift", [5], 0)],
        )
        self.assertEqual(report["anomalies"][0]["message"], "expected 2 fields, found 1")
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(report["columns"][1]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id, name\n1,a,2,b\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(kinds(report), [("duplicate_header", [2], 2), ("duplicate_header", [2], 3)])
        self.assertEqual([column["name"] for column in report["columns"]], ["id", "name", "id", "name"])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n4,null\n"
        report = profile_csv(text)
        column = report["columns"][1]
        self.assertEqual((column["null_count"], column["non_null_count"], column["null_rate"]), (3, 1, 0.75))
        self.assertEqual(kinds(report), [("high_null", [2, 3, 5], 1)])
        self.assertEqual(profile_csv(text, null_threshold=0.8)["anomalies"], [])

    def test_iso_dates_must_be_valid_calendar_dates(self) -> None:
        report = profile_csv("d\n2024-02-29\n2023-02-29\n2024-03-01\n20240302\n")
        self.assertEqual(report["columns"][0]["type"], "iso_date")
        self.assertEqual(kinds(report), [("type_drift", [3], 0), ("type_drift", [5], 0)])
        self.assertEqual(report["columns"][0]["max"], "2024-03-01")

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report, {"dialect": {"delimiter": ","}, "header_line": None,
                                      "row_count": 0, "columns": [], "anomalies": []})
        header_only = profile_csv("a,b\n")
        self.assertEqual(header_only["row_count"], 0)
        self.assertEqual(header_only["columns"][0],
                         {"index": 0, "name": "a", "type": "string", "non_null_count": 0, "null_count": 0,
                          "null_rate": 0.0, "distinct_count": 0, "min": None, "max": None})

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n", delimiter=None)
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([column["type"] for column in report["columns"]], ["int", "int"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "x,x,y\n1,2.5,2024-01-01\n,abc\n1e999,3,true\n"
        first = json.dumps(profile_csv(text), sort_keys=True, allow_nan=False)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    unittest.main()
