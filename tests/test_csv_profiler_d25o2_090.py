import json
import unittest

from repo_ready.csv_profiler_d25o2_090 import profile_csv


def column(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestColumnTypes(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "1,2.5,true,2024-01-05,alpha\n"
            "2,3,false,2024-02-10,beta\n"
            "3,,TRUE,2023-12-31,alpha\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [c["name"] for c in report["columns"]],
            ["id", "price", "active", "joined", "label"],
        )
        self.assertEqual(column(report, "id")["type"], "int")
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        price = column(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual((price["min"], price["max"]), (2.5, 3.0))
        self.assertEqual(price["nulls"], 1)
        self.assertEqual(price["null_rate"], 0.333333)
        self.assertEqual(column(report, "active")["type"], "bool")
        self.assertIsNone(column(report, "active")["min"])
        self.assertEqual(column(report, "joined")["type"], "iso_date")
        self.assertEqual(column(report, "joined")["min"], "2023-12-31")
        self.assertEqual(column(report, "joined")["max"], "2024-02-10")
        label = column(report, "label")
        self.assertEqual(label["type"], "string")
        self.assertEqual(label["distinct"], 2)
        self.assertEqual(report["dialect"]["row_count"], 3)

    def test_iso_date_requires_real_calendar_date(self) -> None:
        report = profile_csv("d\n2024-02-29\n2023-02-29\n")
        self.assertEqual(column(report, "d")["type"], "string")

    def test_float_column_with_integer_and_decimal_values(self) -> None:
        report = profile_csv("x\n1\n2.0\n")
        self.assertEqual(column(report, "x")["type"], "float")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_null_markers_are_excluded(self) -> None:
        report = profile_csv("x,y\n1,NA\nnull,2\n3,\n")
        x = column(report, "x")
        self.assertEqual(x["type"], "int")
        self.assertEqual(x["nulls"], 1)
        self.assertEqual((x["min"], x["max"]), (1, 3))
        self.assertEqual(column(report, "y")["nulls"], 2)

    def test_distinct_counts_non_null_values(self) -> None:
        report = profile_csv("c\na\na\nb\n\n")
        self.assertEqual(column(report, "c")["distinct"], 2)
        self.assertEqual(column(report, "c")["count"], 3)

    def test_quoted_fields_and_semicolon_dialect(self) -> None:
        report = profile_csv('name;note\n"a;b";"x"\nc;y\n')
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(column(report, "name")["distinct"], 2)


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_report_physical_line_numbers(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "found": 2},
                {"line": 4, "expected": 3, "found": 4},
            ],
        )

    def test_blank_lines_are_skipped_but_count_for_line_numbers(self) -> None:
        report = profile_csv("a,b\n1,2\n\n3\n")
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 4, "expected": 2, "found": 1}],
        )
        self.assertEqual(report["dialect"]["row_count"], 2)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"line": 1, "name": "id", "first_index": 0, "index": 2}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])

    def test_high_null_columns(self) -> None:
        text = "a,b,c\n1,,x\n2,,\n3,5,\n"
        report = profile_csv(text, high_null_threshold=0.6)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [
                {"name": "b", "index": 1, "null_rate": 0.666667},
                {"name": "c", "index": 2, "null_rate": 0.666667},
            ],
        )

    def test_high_null_threshold_is_inclusive(self) -> None:
        report = profile_csv("a,b\n1,\n2,3\n", high_null_threshold=0.5)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"name": "b", "index": 1, "null_rate": 0.5}],
        )

    def test_type_drift_with_exact_lines(self) -> None:
        text = "id,score\n1,10\n2,abc\n3,30\n4,4.5\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "score")["type"], "string")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 3, "column": "score", "value": "abc", "expected": "int", "found": "string"},
            ],
        )

    def test_type_drift_for_dates_is_ordered_by_line(self) -> None:
        text = "d\n2024-01-01\n2024-13-01\nnot a date\n2024-01-02\n"
        report = profile_csv(text)
        self.assertEqual(
            [(d["line"], d["found"]) for d in report["anomalies"]["type_drift"]],
            [(3, "string"), (4, "string")],
        )

    def test_clean_file_has_no_anomalies(self) -> None:
        report = profile_csv("a,b\n1,x\n2,y\n")
        self.assertEqual(
            report["anomalies"],
            {
                "ragged_rows": [],
                "duplicate_headers": [],
                "high_null_columns": [],
                "type_drift": [],
            },
        )


class TestEmptyInputsAndValidation(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["dialect"]["row_count"], 0)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(column(report, "a")["count"], 0)
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(column(report, "a")["type"], "string")
        self.assertIsNone(column(report, "a")["min"])

    def test_non_string_text_raises(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n")  # type: ignore[arg-type]

    def test_bad_threshold_raises(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=-0.1)
        with self.assertRaises(TypeError):
            profile_csv("a\n1\n", high_null_threshold=True)

    def test_null_values_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv("a\n1\n", null_values=[1])  # type: ignore[list-item]

    def test_output_is_json_serializable_and_deterministic(self) -> None:
        text = "a,b\n1,2020-01-01\n,\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(json.dumps(first)), first)


if __name__ == "__main__":
    unittest.main()
