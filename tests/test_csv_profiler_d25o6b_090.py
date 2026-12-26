import json
import unittest

from repo_ready.csv_profiler_d25o6b_090 import classify_value, profile_csv


def kinds(report: dict, kind: str) -> list[dict]:
    return [item for item in report["anomalies"] if item["kind"] == kind]


class TestClassifyValue(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-3.5e2"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("hello"), "string")

    def test_nulls(self) -> None:
        for value in ("", "  ", "NULL", "n/a", "None"):
            self.assertIsNone(classify_value(value))

    def test_invalid_iso_date_is_string(self) -> None:
        self.assertEqual(classify_value("2023-02-30"), "string")


class TestProfileColumns(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = "id,price,active,joined,name\n1,2.5,true,2024-01-05,bob\n2,10,false,2023-12-31,amy\n"
        report = profile_csv(text)
        columns = {c["name"]: c for c in report["columns"]}
        self.assertEqual(
            [c["type"] for c in report["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual((columns["id"]["min"], columns["id"]["max"]), (1, 2))
        self.assertEqual((columns["price"]["min"], columns["price"]["max"]), (2.5, 10.0))
        self.assertEqual((columns["active"]["min"], columns["active"]["max"]), (False, True))
        self.assertEqual(columns["name"]["distinct_count"], 2)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates_bounds(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-11-15\n2024-03-01\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual(column["min"], "2023-11-15")
        self.assertEqual(column["max"], "2024-03-01")
        self.assertEqual(column["distinct_count"], 2)

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,label\n1,a\n2,b\nlots,c\n4,d\n"
        report = profile_csv(text)
        qty = report["columns"][0]
        self.assertEqual(qty["type"], "int")
        self.assertEqual(qty["type_counts"], {"int": 3, "string": 1})
        self.assertEqual((qty["min"], qty["max"]), (1, 4))
        drift = kinds(report, "type_drift")
        self.assertEqual(
            drift,
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "index": 0,
                    "column": "qty",
                    "expected": "int",
                    "actual": "string",
                }
            ],
        )

    def test_int_and_float_merge_without_drift(self) -> None:
        report = profile_csv("x\n1\n2.5\n3\n")
        self.assertEqual(report["columns"][0]["type"], "float")
        self.assertEqual(kinds(report, "type_drift"), [])

    def test_null_rate_and_high_null(self) -> None:
        report = profile_csv("a,b\n1,\n2,NULL\n3,x\n4,\n")
        b = report["columns"][1]
        self.assertEqual(b["null_count"], 3)
        self.assertEqual(b["null_rate"], 0.75)
        self.assertEqual(
            kinds(report, "high_null"),
            [{"kind": "high_null", "index": 1, "column": "b", "null_rate": 0.75}],
        )
        self.assertEqual(kinds(profile_csv("a,b\n1,\n2,x\n", null_threshold=0.6), "high_null"), [])


class TestStructuralAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            kinds(report, "ragged_row"),
            [
                {"kind": "ragged_row", "line": 3, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_line_numbers_account_for_blank_and_multiline_records(self) -> None:
        text = 'a,b\n\n1,"multi\nline"\nx,y\n'
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 1)
        drift = kinds(report, "type_drift")
        self.assertEqual([item["line"] for item in drift], [5])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            kinds(report, "duplicate_header"),
            [{"kind": "duplicate_header", "line": 1, "column": "id", "indices": [0, 2]}],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "  \n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertEqual(report["anomalies"], [])


class TestDialectAndDeterminism(unittest.TestCase):
    def test_detects_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "z,a,m\n1,x,2024-01-01\n,y,oops\n3,z\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        self.assertEqual([c["name"] for c in json.loads(first)["columns"]], ["z", "a", "m"])

    def test_rejects_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
