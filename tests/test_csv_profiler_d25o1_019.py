import json
import unittest

from repo_ready.csv_profiler_d25o1_019 import classify_value, profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


def kinds(report: dict, kind: str) -> list[dict]:
    return [item for item in report["anomalies"] if item["kind"] == kind]


class TestClassifyValue(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-3.5e2"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("inf"), "string")


class TestTypeInference(unittest.TestCase):
    def test_infers_each_column_type_and_bounds(self) -> None:
        text = (
            "id,score,active,joined,name\n"
            "1,2.5,true,2024-01-15,bob\n"
            "3,10,false,2023-12-31,alice\n"
            "2,-1.25,true,2024-03-01,carol\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [(col["name"], col["type"]) for col in report["columns"]],
            [
                ("id", "int"),
                ("score", "float"),
                ("active", "bool"),
                ("joined", "iso_date"),
                ("name", "string"),
            ],
        )
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        self.assertEqual(
            (column(report, "score")["min"], column(report, "score")["max"]), (-1.25, 10.0)
        )
        self.assertEqual(
            (column(report, "active")["min"], column(report, "active")["max"]), (False, True)
        )
        self.assertEqual(column(report, "active")["distinct_count"], 2)
        self.assertEqual(
            (column(report, "name")["min"], column(report, "name")["max"]), ("alice", "carol")
        )
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates_bounds_and_invalid_dates(self) -> None:
        text = "when\n2024-02-29\n2023-06-01\n2024-13-01\n2025-01-01\n"
        report = profile_csv(text)
        when = column(report, "when")
        self.assertEqual(when["type"], "iso_date")
        self.assertEqual((when["min"], when["max"]), ("2023-06-01", "2025-01-01"))
        drift = kinds(report, "type_drift")
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["value"], "2024-13-01")

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,note\n1,a\n2,b\nmany,c\n4,d\n5.5,e\n"
        report = profile_csv(text)
        qty = column(report, "qty")
        self.assertEqual(qty["type"], "float")
        self.assertEqual((qty["min"], qty["max"]), (1.0, 5.5))
        drift = kinds(report, "type_drift")
        self.assertEqual(
            [(item["line"], item["column"], item["actual"]) for item in drift],
            [(4, "qty", "string")],
        )

    def test_null_rates_and_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,n/a\n4,x\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        b = column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (3, 0.75, 1))
        high = kinds(report, "high_null_column")
        self.assertEqual([item["column"] for item in high], ["b"])
        self.assertEqual(kinds(profile_csv(text, high_null_threshold=0.8), "high_null_column"), [])


class TestStructuralAnomalies(unittest.TestCase):
    def test_ragged_rows_with_line_numbers(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = kinds(report, "ragged_row")
        self.assertEqual(
            [(item["line"], item["actual_fields"]) for item in ragged],
            [(3, 2), (5, 4)],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)
        self.assertEqual(report["row_count"], 3)

    def test_multiline_record_reports_start_line(self) -> None:
        text = 'a,b\n1,"x\ny"\n2\n'
        ragged = kinds(profile_csv(text), "ragged_row")
        self.assertEqual([item["line"] for item in ragged], [4])

    def test_duplicate_headers(self) -> None:
        text = "id,name,id,name,x\n1,a,2,b,c\n"
        report = profile_csv(text)
        duplicates = kinds(report, "duplicate_header")
        self.assertEqual(
            [(item["line"], item["column"], item["column_indexes"]) for item in duplicates],
            [(1, "id", [0, 2]), (1, "name", [1, 3])],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [0, 1, 2, 3, 4])


class TestReportShape(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(column(report, "a")["min"], None)
        self.assertEqual(report["anomalies"], [])

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b"])

    def test_deterministic_and_json_serializable(self) -> None:
        text = "id,id,v\n1,2,3\n4,5\nx,6,2024-01-01\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        lines = [item["line"] for item in profile_csv(text)["anomalies"] if item["line"]]
        self.assertEqual(lines, sorted(lines))

    def test_rejects_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
