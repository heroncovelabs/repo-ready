import json
import unittest

from repo_ready.csv_profiler_m23_a09 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


def anomalies(report: dict, kind: str) -> list[dict]:
    return [a for a in report["anomalies"] if a["kind"] == kind]


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        report = profile_csv(
            "id,price,active,born,name\n"
            "3,1.5,true,2024-01-02,bob\n"
            "1,2,No,2023-12-31,alice\n"
            "2,-0.5e1,yes,2024-03-01,bob\n"
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [(c["name"], c["type"]) for c in report["columns"]],
            [
                ("id", "int"),
                ("price", "float"),
                ("active", "bool"),
                ("born", "iso_date"),
                ("name", "string"),
            ],
        )
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        self.assertEqual(
            (column(report, "price")["min"], column(report, "price")["max"]), (-5.0, 2.0)
        )
        self.assertEqual(
            (column(report, "active")["min"], column(report, "active")["max"]), (False, True)
        )
        self.assertEqual(column(report, "name")["distinct_count"], 2)
        self.assertEqual(
            (column(report, "name")["min"], column(report, "name")["max"]), ("alice", "bob")
        )
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("d\n2024-02-29\n2023-01-15\n2023-02-29\n20240101\n")
        born = column(report, "d")
        self.assertEqual(born["type"], "iso_date")
        self.assertEqual((born["min"], born["max"]), ("2023-01-15", "2024-02-29"))
        self.assertEqual(
            [(a["line"], a["value"]) for a in anomalies(report, "type_drift")],
            [(4, "2023-02-29"), (5, "20240101")],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        report = profile_csv("qty\n1\n2\noops\n\n4\nTRUE\n")
        qty = column(report, "qty")
        self.assertEqual(qty["type"], "int")
        self.assertEqual(qty["type_counts"], {"int": 3, "bool": 1, "string": 1})
        self.assertEqual((qty["min"], qty["max"]), (1, 4))
        drift = anomalies(report, "type_drift")
        self.assertEqual([(a["line"], a["actual"]) for a in drift], [(4, "string"), (7, "bool")])
        self.assertTrue(all(a["expected"] == "int" for a in drift))

    def test_ints_widen_into_float_column(self) -> None:
        report = profile_csv("x\n1\n2.5\n3\n")
        x = column(report, "x")
        self.assertEqual(x["type"], "float")
        self.assertEqual((x["min"], x["max"]), (1.0, 3.0))
        self.assertEqual(report["anomalies"], [])

    def test_null_rates_and_high_null(self) -> None:
        report = profile_csv("a,b\n1,\n2,NA\n3,x\n4,null\n", null_threshold=0.5)
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        b = column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"], b["non_null_count"]), (3, 0.75, 1))
        self.assertEqual(
            anomalies(report, "high_null"),
            [{"kind": "high_null", "column": "b", "index": 1, "null_rate": 0.75, "lines": [2, 3, 5]}],
        )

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
        self.assertEqual(column(report, "c")["max"], 8)

    def test_multiline_record_uses_start_line(self) -> None:
        report = profile_csv('a,b\n1,"two\nlines"\nx,y,z\n')
        self.assertEqual([a["line"] for a in anomalies(report, "ragged_row")], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name, id ,name,id\n1,a,2,b,3\n")
        self.assertEqual(report["dialect"]["header_line"], 2)
        self.assertEqual(
            anomalies(report, "duplicate_header"),
            [
                {"kind": "duplicate_header", "line": 2, "column": "id", "indices": [0, 2, 4]},
                {"kind": "duplicate_header", "line": 2, "column": "name", "indices": [1, 3]},
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            column(report, "a"),
            {
                "index": 0,
                "name": "a",
                "type": "string",
                "type_counts": {},
                "non_null_count": 0,
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 0,
                "min": None,
                "max": None,
            },
        )
        self.assertEqual(report["anomalies"], [])

    def test_dialect_sniffing_and_override(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n3;4\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        report = profile_csv("a|b\n1|2\n", delimiter=",")
        self.assertEqual([c["name"] for c in report["columns"]], ["a|b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,z\n1,x,2024-01-01\n2,,3\nbad,y\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        kinds = [a["kind"] for a in profile_csv(text)["anomalies"]]
        order = ["duplicate_header", "ragged_row", "type_drift", "high_null"]
        self.assertEqual(kinds, sorted(kinds, key=order.index))
        self.assertEqual([c["name"] for c in profile_csv(text)["columns"]], ["z", "a", "z"])


if __name__ == "__main__":
    unittest.main()
