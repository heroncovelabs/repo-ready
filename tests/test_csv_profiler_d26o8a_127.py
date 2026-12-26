import json
import unittest

from repo_ready.csv_profiler_d26o8a_127 import (
    infer_value_type,
    profile_csv,
    sniff_delimiter,
)


def _kinds(report, kind):
    return [a for a in report["anomalies"] if a["kind"] == kind]


class TestInferValueType(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(infer_value_type("42"), "int")
        self.assertEqual(infer_value_type("-7"), "int")
        self.assertEqual(infer_value_type("3.5"), "float")
        self.assertEqual(infer_value_type("1e3"), "float")
        self.assertEqual(infer_value_type("TRUE"), "bool")
        self.assertEqual(infer_value_type("false"), "bool")
        self.assertEqual(infer_value_type("2024-02-29"), "iso_date")
        self.assertEqual(infer_value_type("hello"), "string")

    def test_invalid_iso_date_is_string(self) -> None:
        self.assertEqual(infer_value_type("2023-02-29"), "string")
        self.assertEqual(infer_value_type("2024-13-01"), "string")
        self.assertEqual(infer_value_type("2024/01/01"), "string")


class TestProfileColumns(unittest.TestCase):
    def test_mixed_types_profile(self) -> None:
        text = (
            "id,price,active,name\n"
            "1,9.5,true,bob\n"
            "2,10,false,alice\n"
            "3,,true,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [c["name"] for c in report["columns"]], ["id", "price", "active", "name"]
        )
        by_name = {c["name"]: c for c in report["columns"]}

        self.assertEqual(by_name["id"]["type"], "int")
        self.assertEqual((by_name["id"]["min"], by_name["id"]["max"]), (1, 3))
        self.assertEqual(by_name["id"]["distinct_count"], 3)

        price = by_name["price"]
        self.assertEqual(price["type"], "float")
        self.assertEqual(price["type_counts"], {"int": 1, "float": 1})
        self.assertEqual((price["min"], price["max"]), (9.5, 10.0))
        self.assertEqual(price["null_count"], 1)
        self.assertAlmostEqual(price["null_rate"], 1 / 3, places=5)

        self.assertEqual(by_name["active"]["type"], "bool")
        self.assertEqual((by_name["active"]["min"], by_name["active"]["max"]), (False, True))

        name = by_name["name"]
        self.assertEqual(name["type"], "string")
        self.assertEqual(name["distinct_count"], 2)
        self.assertEqual((name["min"], name["max"]), ("alice", "bob"))
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        text = "when\n2024-03-01\n2023-12-31\n2024-01-15\n"
        column = profile_csv(text)["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual(column["min"], "2023-12-31")
        self.assertEqual(column["max"], "2024-03-01")

    def test_null_tokens(self) -> None:
        text = "a,b\n1,NA\n2,null\n3,x\n4, \n"
        column = profile_csv(text)["columns"][1]
        self.assertEqual(column["null_count"], 3)
        self.assertEqual(column["null_rate"], 0.75)

    def test_semicolon_dialect(self) -> None:
        text = "a;b\n1;2\n3;4\n"
        self.assertEqual(sniff_delimiter(text), ";")
        report = profile_csv(text)
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n10,11,12\n"
        report = profile_csv(text, delimiter=",")
        self.assertEqual(
            _kinds(report, "ragged_row"),
            [
                {"kind": "ragged_row", "line": 3, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_line_numbers_account_for_blank_and_multiline_records(self) -> None:
        text = 'a,b\n\n1,"two\nlines"\nx,y\n4,z\n'
        report = profile_csv(text, delimiter=",")
        self.assertEqual(report["row_count"], 3)
        drift = _kinds(report, "type_drift")
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 5)
        self.assertEqual(drift[0]["column"], "a")

    def test_duplicate_headers(self) -> None:
        text = "id,name,id,name,id\n1,a,2,b,3\n"
        report = profile_csv(text)
        self.assertEqual(
            _kinds(report, "duplicate_header"),
            [
                {"kind": "duplicate_header", "line": 1, "column": "id", "index": 2, "first_index": 0},
                {"kind": "duplicate_header", "line": 1, "column": "name", "index": 3, "first_index": 1},
                {"kind": "duplicate_header", "line": 1, "column": "id", "index": 4, "first_index": 0},
            ],
        )
        self.assertEqual(len(report["columns"]), 5)

    def test_high_null_column(self) -> None:
        text = "a,b\n1,\n2,\n3,x\n"
        anomalies = _kinds(profile_csv(text), "high_null")
        self.assertEqual(len(anomalies), 1)
        self.assertEqual(anomalies[0]["column"], "b")
        self.assertEqual(anomalies[0]["line"], 1)
        self.assertEqual(anomalies[0]["null_lines"], [2, 3])

    def test_high_null_threshold(self) -> None:
        text = "a,b\n1,\n2,x\n"
        self.assertEqual(_kinds(profile_csv(text), "high_null"), [])
        self.assertEqual(len(_kinds(profile_csv(text, high_null_threshold=0.4), "high_null")), 1)
        with self.assertRaises(ValueError):
            profile_csv(text, high_null_threshold=1.5)

    def test_type_drift(self) -> None:
        text = "n,d\n1,2024-01-01\n2,2024-01-02\noops,2024-01-03\n4,soon\n"
        drift = _kinds(profile_csv(text), "type_drift")
        self.assertEqual(
            [(a["line"], a["column"], a["expected"], a["actual"]) for a in drift],
            [(4, "n", "int", "string"), (5, "d", "iso_date", "string")],
        )

    def test_anomalies_sorted_by_line(self) -> None:
        text = "a,a\n1,2\nx\n3,4\n"
        report = profile_csv(text, delimiter=",")
        self.assertEqual(
            [(a["line"], a["kind"]) for a in report["anomalies"]],
            [(1, "duplicate_header"), (3, "ragged_row"), (3, "type_drift")],
        )


class TestReportShape(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\N{ZERO WIDTH NO-BREAK SPACE}"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertIsNone(report["header_line"])
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            [(c["name"], c["type"], c["null_rate"], c["min"]) for c in report["columns"]],
            [("a", "string", 0.0, None), ("b", "string", 0.0, None)],
        )

    def test_json_serializable_and_deterministic(self) -> None:
        text = "z,a,a\n1,2024-01-01,true\n2.5,,maybe\n,x\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        decoded = json.loads(first)
        self.assertEqual([c["index"] for c in decoded["columns"]], [0, 1, 2])
        self.assertEqual([c["name"] for c in decoded["columns"]], ["z", "a", "a"])


if __name__ == "__main__":
    unittest.main()
