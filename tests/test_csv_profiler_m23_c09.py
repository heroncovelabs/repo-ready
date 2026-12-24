import json
import unittest

from repo_ready.csv_profiler_m23_c09 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


def kinds(report: dict, kind: str) -> list[dict]:
    return [a for a in report["anomalies"] if a["kind"] == kind]


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_types_bounds_nulls_and_distinct_counts(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "3,1.5,true,2024-01-31,bob\n"
            "1,2,false,2023-12-01,amy\n"
            "2,,TRUE,2024-02-29,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["dialect"], {"delimiter": ","})
        self.assertEqual(report["header"], ["id", "price", "active", "joined", "name"])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([c["name"] for c in report["columns"]], report["header"])
        self.assertEqual(
            [c["type"] for c in report["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual(column(report, "id")["min"], 1)
        self.assertEqual(column(report, "id")["max"], 3)
        price = column(report, "price")
        self.assertEqual((price["min"], price["max"]), (1.5, 2.0))
        self.assertEqual(price["null_count"], 1)
        self.assertEqual(price["null_rate"], 0.333333)
        self.assertEqual((column(report, "active")["min"], column(report, "active")["max"]), (False, True))
        joined = column(report, "joined")
        self.assertEqual((joined["min"], joined["max"]), ("2023-12-01", "2024-02-29"))
        self.assertEqual(column(report, "name")["distinct_count"], 2)
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates_reject_impossible_dates(self) -> None:
        report = profile_csv("d\n2024-01-01\n2024-03-15\n2023-02-29\n")
        col = column(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual(col["type_counts"], {"iso_date": 2, "string": 1})
        self.assertEqual((col["min"], col["max"]), ("2024-01-01", "2024-03-15"))
        self.assertEqual(
            kinds(report, "type_drift"),
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "column": "d",
                    "position": 1,
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "2023-02-29",
                }
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,label\n1,a\n2,b\nmany,c\n4,7\n2.5,d\n"
        report = profile_csv(text)
        qty = column(report, "qty")
        self.assertEqual(qty["type"], "int")
        self.assertEqual(qty["type_counts"], {"int": 3, "float": 1, "string": 1})
        self.assertEqual((qty["min"], qty["max"]), (1, 4))
        drift = [(a["line"], a["column"], a["actual"]) for a in kinds(report, "type_drift")]
        self.assertEqual(drift, [(4, "qty", "string"), (5, "label", "int"), (6, "qty", "float")])

    def test_int_and_float_mix_widens_to_float(self) -> None:
        report = profile_csv("x\n1\n2.5\n-3\n")
        col = column(report, "x")
        self.assertEqual(col["type"], "float")
        self.assertEqual((col["min"], col["max"]), (-3.0, 2.5))
        self.assertEqual(report["anomalies"], [])

    def test_ragged_rows_use_physical_line_numbers(self) -> None:
        text = 'a,b,c\n1,2,3\n\n4,5\n"multi\nline",8,9,10\n7,8,9\n'
        report = profile_csv(text, delimiter=",")
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(
            kinds(report, "ragged_row"),
            [
                {"kind": "ragged_row", "line": 4, "expected_fields": 3, "actual_fields": 2},
                {"kind": "ragged_row", "line": 5, "expected_fields": 3, "actual_fields": 4},
            ],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id, name\n1,x,2,y\n")
        self.assertEqual(report["header"], ["id", "name", "id", "name"])
        self.assertEqual(
            kinds(report, "duplicate_header"),
            [
                {"kind": "duplicate_header", "line": 2, "column": "id", "position": 3, "first_position": 1},
                {"kind": "duplicate_header", "line": 2, "column": "name", "position": 4, "first_position": 2},
            ],
        )
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,NULL\n3,n/a\n4,x\n", high_null_threshold=0.75)
        self.assertEqual(
            kinds(report, "high_null"),
            [{"kind": "high_null", "line": 1, "column": "b", "position": 2, "null_rate": 0.75}],
        )
        self.assertEqual(column(report, "a")["null_rate"], 0.0)

    def test_empty_inputs(self) -> None:
        expected = {
            "dialect": {"delimiter": ","},
            "header": [],
            "row_count": 0,
            "columns": [],
            "anomalies": [],
        }
        self.assertEqual(profile_csv(""), expected)
        self.assertEqual(profile_csv("\n\n"), expected)

    def test_header_only_has_all_null_string_columns(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["type"], "string")
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertIsNone(column(report, "a")["min"])
        self.assertEqual(report["anomalies"], [])

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual(report["header"], ["a", "b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "k,v,k\n1,true\n2,maybe,3\n,false,4\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        lines = [a["line"] for a in json.loads(first)["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
