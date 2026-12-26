import json
import unittest

from repo_ready.csv_profiler_d26o7a_063 import classify_value, profile_csv, render_json


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


def anomalies(report: dict, kind: str) -> list[dict]:
    return [item for item in report["anomalies"] if item["kind"] == kind]


class TestClassifyValue(unittest.TestCase):
    def test_scalar_kinds(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-3.5e2"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("hello"), "string")

    def test_nulls(self) -> None:
        for value in ("", "  ", "NA", "null", "None", "n/a"):
            self.assertIsNone(classify_value(value))

    def test_invalid_calendar_date_is_string(self) -> None:
        self.assertEqual(classify_value("2023-02-29"), "string")


class TestTypeInference(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = (
            "id,price,active,label\n"
            "1,9.5,true,a\n"
            "2,10,false,b\n"
            "3,,true,a\n"
        )
        report = profile_csv(text)
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "float", "bool", "string"])
        price = column(report, "price")
        self.assertEqual(price["min"], 9.5)
        self.assertEqual(price["max"], 10.0)
        self.assertEqual(price["null_count"], 1)
        self.assertAlmostEqual(price["null_rate"], 0.333333)
        self.assertEqual(price["type_counts"], {"float": 1, "int": 1})
        self.assertEqual(column(report, "id")["min"], 1)
        self.assertEqual(column(report, "id")["max"], 3)
        self.assertEqual(column(report, "active")["min"], False)
        label = column(report, "label")
        self.assertEqual(label["distinct_count"], 2)
        self.assertEqual((label["min"], label["max"]), ("a", "b"))
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n2024-01-15\n"
        day = profile_csv(text)["columns"][0]
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual(day["min"], "2023-12-31")
        self.assertEqual(day["max"], "2024-03-01")

    def test_no_majority_falls_back_to_string(self) -> None:
        report = profile_csv("v\n1\nx\ntrue\n2024-01-01\n")
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(anomalies(report, "type_drift"), [])


class TestAnomalies(unittest.TestCase):
    def test_type_drift_line_numbers(self) -> None:
        text = "id,when\n1,2024-01-01\noops,2024-01-02\n3,soon\n4,2024-01-04\n"
        drift = anomalies(profile_csv(text), "type_drift")
        self.assertEqual(
            [(d["line"], d["column"], d["expected"], d["actual"], d["value"]) for d in drift],
            [(3, "id", "int", "string", "oops"), (4, "when", "iso_date", "string", "soon")],
        )

    def test_drift_excluded_from_bounds(self) -> None:
        report = profile_csv("n\n5\n7\nzzz\n")
        self.assertEqual((column(report, "n")["min"], column(report, "n")["max"]), (5, 7))

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = anomalies(report, "ragged_row")
        self.assertEqual(
            [(r["line"], r["expected"], r["actual"]) for r in ragged], [(3, 3, 2), (5, 3, 4)]
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_multiline_record_reports_start_line(self) -> None:
        text = 'a,b\n"x\ny",1\n2\n'
        ragged = anomalies(profile_csv(text), "ragged_row")
        self.assertEqual([r["line"] for r in ragged], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,3\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            anomalies(report, "duplicate_header"),
            [
                {"kind": "duplicate_header", "line": 2, "name": "id", "indexes": [0, 2]},
                {"kind": "duplicate_header", "line": 2, "name": "name", "indexes": [1, 3]},
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n"
        high = anomalies(profile_csv(text), "high_null_column")
        self.assertEqual(len(high), 1)
        self.assertEqual(high[0]["column"], "b")
        self.assertEqual(high[0]["lines"], [2, 3])
        self.assertEqual(anomalies(profile_csv(text, high_null_threshold=0.9), "high_null_column"), [])

    def test_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestReport(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "  \n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertIsNone(column(report, "a")["min"])

    def test_dialect_sniffing(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter="|")["dialect"]["delimiter"], "|")

    def test_deterministic_and_json_serializable(self) -> None:
        text = "b,a\n1,x\n,2024-01-01\nz,y,extra\n"
        first = render_json(profile_csv(text))
        self.assertEqual(first, render_json(profile_csv(text)))
        decoded = json.loads(first)
        self.assertEqual([c["name"] for c in decoded["columns"]], ["b", "a"])


if __name__ == "__main__":
    unittest.main()
