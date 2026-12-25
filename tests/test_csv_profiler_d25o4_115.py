import json
import unittest

from repo_ready.csv_profiler_d25o4_115 import classify_value, profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


def anomalies(report: dict, kind: str) -> list[dict]:
    return [anomaly for anomaly in report["anomalies"] if anomaly["kind"] == kind]


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(classify_value("-12"), "int")
        self.assertEqual(classify_value("3.5e2"), "float")
        self.assertEqual(classify_value("True"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("1e999"), "string")
        self.assertEqual(classify_value("hello"), "string")

    def test_nulls(self) -> None:
        for value in ("", "  ", "NA", "null", "None", "NaN"):
            self.assertIsNone(classify_value(value))


class TestColumnProfiles(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        report = profile_csv(
            "id,price,active,joined,name\n"
            "3,1.5,true,2024-03-01,bob\n"
            "1,2,false,2023-12-31,alice\n"
            "2,10.25,yes,2024-01-15,bob\n"
        )
        self.assertEqual([col["name"] for col in report["columns"]], ["id", "price", "active", "joined", "name"])
        self.assertEqual([col["index"] for col in report["columns"]], [0, 1, 2, 3, 4])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])

        self.assertEqual(column(report, "id")["type"], "int")
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        price = column(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual((price["min"], price["max"]), (1.5, 10.25))
        self.assertEqual(price["type_counts"], {"int": 1, "float": 2})
        active = column(report, "active")
        self.assertEqual(active["type"], "bool")
        self.assertEqual((active["min"], active["max"]), (False, True))
        name = column(report, "name")
        self.assertEqual(name["type"], "string")
        self.assertEqual(name["distinct_count"], 2)
        self.assertEqual((name["min"], name["max"]), ("alice", "bob"))

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-02-29\n2023-01-01\n2024-12-31\n")
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-01-01", "2024-12-31"))
        self.assertEqual(report["anomalies"], [])

    def test_invalid_iso_date_is_type_drift(self) -> None:
        report = profile_csv("day\n2024-01-01\n2024-13-01\n2024-01-03\n")
        self.assertEqual(column(report, "day")["type"], "iso_date")
        self.assertEqual(column(report, "day")["max"], "2024-01-03")
        self.assertEqual(
            anomalies(report, "type_drift"),
            [
                {
                    "kind": "type_drift",
                    "line": 3,
                    "column": "day",
                    "index": 0,
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "2024-13-01",
                }
            ],
        )

    def test_null_rate_and_distinct_count(self) -> None:
        report = profile_csv("a,b\n1,x\n,x\nNA,y\n1,\n")
        a = column(report, "a")
        self.assertEqual((a["null_count"], a["null_rate"], a["distinct_count"]), (2, 0.5, 1))
        b = column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (1, 0.25, 2))

    def test_all_null_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        b = column(report, "b")
        self.assertEqual((b["type"], b["min"], b["max"], b["null_rate"]), ("string", None, None, 1.0))


class TestAnomalies(unittest.TestCase):
    def test_mixed_types_report_drift_lines(self) -> None:
        report = profile_csv("qty\n1\n2\nmany\n4\ntrue\n")
        self.assertEqual(column(report, "qty")["type"], "int")
        self.assertEqual(column(report, "qty")["type_counts"], {"int": 3, "bool": 1, "string": 1})
        self.assertEqual((column(report, "qty")["min"], column(report, "qty")["max"]), (1, 4))
        drift = anomalies(report, "type_drift")
        self.assertEqual([(d["line"], d["actual"], d["value"]) for d in drift], [(4, "string", "many"), (6, "bool", "true")])

    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            anomalies(report, "ragged_row"),
            [
                {"kind": "ragged_row", "line": 3, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_line_numbers_skip_blank_and_multiline_records(self) -> None:
        report = profile_csv('a,b\n\n1,"two\nlines"\n\nx,three\n4\n')
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([d["line"] for d in anomalies(report, "type_drift")], [6])
        self.assertEqual([d["line"] for d in anomalies(report, "ragged_row")], [7])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            anomalies(report, "duplicate_header"),
            [
                {"kind": "duplicate_header", "line": 1, "column": "id", "indices": [0, 2]},
                {"kind": "duplicate_header", "line": 1, "column": "name", "indices": [1, 3]},
            ],
        )
        self.assertEqual([col["name"] for col in report["columns"]], ["id", "name", "id", "name", "x"])

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n4,\n")
        self.assertEqual(
            anomalies(report, "high_null"),
            [{"kind": "high_null", "column": "b", "index": 1, "null_rate": 0.75, "lines": [2, 3, 5]}],
        )
        self.assertEqual(anomalies(profile_csv("a,b\n1,\n2,\n3,x\n4,\n", high_null_threshold=0.8), "high_null"), [])

    def test_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)

    def test_anomalies_in_reading_order(self) -> None:
        report = profile_csv("a,b,a\n1,x,\nz,y\n3,,\n")
        self.assertEqual(
            [(d["kind"], d.get("line")) for d in report["anomalies"]],
            [
                ("duplicate_header", 1),
                ("ragged_row", 3),
                ("type_drift", 3),
                ("high_null", None),
            ],
        )


class TestInputsAndDialect(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([col["null_rate"] for col in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"], [])

    def test_sniffs_delimiter(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n3;4\n")["dialect"], {"delimiter": ";"})
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"], {"delimiter": "\t"})
        self.assertEqual(profile_csv("a\n1\n")["dialect"], {"delimiter": ","})

    def test_explicit_delimiter_and_bom(self) -> None:
        report = profile_csv(chr(0xFEFF) + "a|b\r\n1|2\r\n", delimiter="|")
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b"])
        self.assertEqual(column(report, "b")["max"], 2)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,score,when,id\n1,2.5,2024-01-01,x\n2,oops,2024-01-02\n,3,,y\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        self.assertEqual(json.loads(first), profile_csv(text))


if __name__ == "__main__":
    unittest.main()
