import json
import unittest

from repo_ready.csv_profiler_d25o2_103 import infer_value_type, profile_csv


def column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


class TestInferValueType(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(infer_value_type("42"), "int")
        self.assertEqual(infer_value_type("-3.5e2"), "float")
        self.assertEqual(infer_value_type("TRUE"), "bool")
        self.assertEqual(infer_value_type("2024-02-29"), "iso_date")
        self.assertEqual(infer_value_type("hello"), "string")

    def test_nulls(self) -> None:
        for token in ("", "  ", "NULL", "n/a", "None", "NA"):
            self.assertIsNone(infer_value_type(token))

    def test_invalid_calendar_date_is_string(self) -> None:
        self.assertEqual(infer_value_type("2023-02-30"), "string")


class TestColumnProfiles(unittest.TestCase):
    def test_types_bounds_and_distinct_counts(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,9.5,true,2024-01-05,alice\n"
            "2,10,false,2023-12-31,bob\n"
            "3,,true,2024-03-01,alice\n"
        )
        report = profile_csv(text)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "joined", "name"])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])
        self.assertEqual(report["row_count"], 3)

        ids = column(report, "id")
        self.assertEqual((ids["type"], ids["min"], ids["max"], ids["distinct_count"]), ("int", 1, 3, 3))

        price = column(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual((price["min"], price["max"]), (9.5, 10.0))
        self.assertEqual(price["null_count"], 1)
        self.assertAlmostEqual(price["null_rate"], 0.333333)

        active = column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))

        name = column(report, "name")
        self.assertEqual((name["type"], name["distinct_count"]), ("string", 2))
        self.assertEqual((name["min"], name["max"]), ("alice", "bob"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-02-29\n2023-01-01\n2024-12-31\n")
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-01-01", "2024-12-31"))

    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "id,value\n1,10\n2,abc\n3,30\n4,2024-01-01\n5,40\n"
        report = profile_csv(text)
        value = column(report, "value")
        self.assertEqual(value["type"], "int")
        self.assertEqual(value["type_counts"], {"int": 3, "iso_date": 1, "string": 1})
        self.assertEqual((value["min"], value["max"]), (10, 40))
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["actual"], d["value"]) for d in drift], [(3, "string", "abc"), (5, "iso_date", "2024-01-01")])
        self.assertTrue(all(d["expected"] == "int" and d["column"] == "value" for d in drift))

    def test_ints_mixed_with_floats_are_not_drift(self) -> None:
        report = profile_csv("x\n1\n2.5\n3\n")
        self.assertEqual(column(report, "x")["type"], "float")
        self.assertEqual(report["anomalies"]["type_drift"], [])


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_with_line_numbers(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n10,11,12\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}, {"line": 5, "expected": 3, "actual": 4}],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_multiline_record_reports_start_line(self) -> None:
        text = 'a,b\n1,"multi\nline"\n2,x,extra\n'
        report = profile_csv(text)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 3}])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,3\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "line": 1, "indexes": [1, 3]}, {"name": "name", "line": 1, "indexes": [2, 4]}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id", "name", "x"])

    def test_header_after_blank_lines(self) -> None:
        report = profile_csv("\n\nk,k\n1,2\n")
        self.assertEqual(report["header_line"], 3)
        self.assertEqual(report["anomalies"]["duplicate_headers"][0]["line"], 3)

    def test_high_null_columns(self) -> None:
        text = "a,b,c\n1,,\n2,,x\n3,NULL,\n4,5,y\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "index": 2, "null_rate": 0.75}, {"column": "c", "index": 3, "null_rate": 0.5}],
        )
        strict = profile_csv(text, null_threshold=0.6)
        self.assertEqual([c["column"] for c in strict["anomalies"]["high_null_columns"]], ["b"])


class TestEdgeCasesAndDeterminism(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertIsNone(report["header_line"])
            self.assertTrue(all(v == [] for v in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_sniffs_semicolon_dialect(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(column(report, "a")["type"], "int")

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "id,id,when\n1,x,2024-01-01\n2,,nope\n3\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first)["row_count"], 3)


if __name__ == "__main__":
    unittest.main()
