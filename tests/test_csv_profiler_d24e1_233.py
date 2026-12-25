import json
import unittest

from repo_ready.csv_profiler_d24e1_233 import classify_value, profile_csv


def column(report, name):
    (match,) = [col for col in report["columns"] if col["name"] == name]
    return match


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        cases = {
            "": "null",
            " NA ": "null",
            "null": "null",
            "True": "bool",
            "no": "bool",
            "-42": "int",
            "3.5": "float",
            "1e3": "float",
            ".5": "float",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "2024-1-01": "string",
            "nan": "string",
            "hello": "string",
        }
        for raw, kind in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(classify_value(raw), kind)


class TestTypeInference(unittest.TestCase):
    def test_column_types_and_bounds(self) -> None:
        report = profile_csv(
            "id,price,active,joined,name\n"
            "1,9.5,true,2024-01-05,bob\n"
            "2,10,false,2023-12-31,alice\n"
            "3,,yes,2024-03-01,bob\n"
        )
        self.assertEqual(
            [(c["name"], c["type"]) for c in report["columns"]],
            [
                ("id", "int"),
                ("price", "float"),
                ("active", "bool"),
                ("joined", "iso_date"),
                ("name", "string"),
            ],
        )
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        price = column(report, "price")
        self.assertEqual((price["min"], price["max"]), (9.5, 10.0))
        self.assertEqual(price["null_count"], 1)
        self.assertAlmostEqual(price["null_rate"], 1 / 3, places=5)
        active = column(report, "active")
        self.assertEqual((active["min"], active["max"]), (False, True))
        name = column(report, "name")
        self.assertEqual(name["distinct_count"], 2)
        self.assertEqual((name["min"], name["max"]), ("alice", "bob"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates_bounds_and_invalid_date_drift(self) -> None:
        report = profile_csv("day\n2024-05-01\n2023-01-15\n2024-13-01\n2024-02-29\n")
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-01-15", "2024-05-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "index": 1,
                    "column": "day",
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "2024-13-01",
                }
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        report = profile_csv("qty,label\n1,a\n2,b\nmany,c\n4,5\n\n6,d\n")
        qty = column(report, "qty")
        self.assertEqual(qty["type"], "int")
        self.assertEqual((qty["min"], qty["max"]), (1, 6))
        self.assertEqual(qty["distinct_count"], 5)
        drift = report["anomalies"]["type_drift"]
        self.assertEqual(
            [(d["line"], d["column"], d["actual"], d["value"]) for d in drift],
            [(4, "qty", "string", "many"), (5, "label", "int", "5")],
        )

    def test_type_tie_goes_to_first_seen_kind(self) -> None:
        report = profile_csv("v\nx\n1\n")
        self.assertEqual(column(report, "v")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 3)

    def test_all_null_column_is_string_without_bounds(self) -> None:
        report = profile_csv("a,b\n1,\n2,NULL\n")
        b = column(report, "b")
        self.assertEqual((b["type"], b["min"], b["max"], b["null_rate"]), ("string", None, None, 1.0))


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_line_numbers_account_for_multiline_fields_and_blank_lines(self) -> None:
        report = profile_csv('\nnote,n\n"multi\nline",1\n\nshort\n')
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 6, "expected": 2, "actual": 1}])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id, name\n1,a,2,b\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 1, "name": "id", "indexes": [1, 3]},
                {"line": 1, "name": "name", "indexes": [2, 4]},
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b,c\n1,,\n2,x,\n3,,y\n", null_threshold=0.6)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [
                {"index": 2, "name": "b", "null_rate": 0.666667},
                {"index": 3, "name": "c", "null_rate": 0.666667},
            ],
        )
        self.assertFalse(column(report, "a")["high_null"])

    def test_invalid_threshold_rejected(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)


class TestDialectAndEdges(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", " , \n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["row_count"], 0)
                self.assertIsNone(report["header_line"])
                self.assertTrue(all(v == [] for v in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        a = column(report, "a")
        self.assertEqual((a["null_rate"], a["high_null"], a["min"]), (0.0, False, None))

    def test_semicolon_delimiter_is_sniffed(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_explicit_delimiter_and_bom(self) -> None:
        report = profile_csv("\N{BYTE ORDER MARK}a|b\n1|x\n", delimiter="|")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,z\n1,2024-01-01,x\nfoo,,y\n3\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        self.assertEqual([c["name"] for c in json.loads(first)["columns"]], ["z", "a", "z"])


if __name__ == "__main__":
    unittest.main()
