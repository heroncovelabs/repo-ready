import json
import unittest

from repo_ready.csv_profiler_d26o7c_139 import detect_dialect, profile_csv


def column(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestDetectDialect(unittest.TestCase):
    def test_comma_default(self) -> None:
        self.assertEqual(detect_dialect("a,b,c\n1,2,3\n")["delimiter"], ",")

    def test_semicolon_and_tab_and_pipe(self) -> None:
        self.assertEqual(detect_dialect("a;b;c\n1;2;3\n")["delimiter"], ";")
        self.assertEqual(detect_dialect("a\tb\n1\t2\n")["delimiter"], "\t")
        self.assertEqual(detect_dialect("a|b|c|d\n")["delimiter"], "|")

    def test_line_terminator_styles(self) -> None:
        self.assertEqual(detect_dialect("a,b\r\n1,2\r\n")["line_terminator"], "\\r\\n")
        self.assertEqual(detect_dialect("a,b\n1,2\n")["line_terminator"], "\\n")
        self.assertEqual(detect_dialect("a,b")["line_terminator"], "none")

    def test_empty_text_defaults_to_comma(self) -> None:
        self.assertEqual(detect_dialect("")["delimiter"], ",")

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            detect_dialect(b"a,b")  # type: ignore[arg-type]


class TestProfileTypes(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = "id,score,active,name\n1,1.5,true,ann\n2,2,false,bob\n3,,yes,cy\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "id")["type"], "int")
        self.assertEqual(column(report, "score")["type"], "float")
        self.assertEqual(column(report, "active")["type"], "bool")
        self.assertEqual(column(report, "name")["type"], "string")
        self.assertEqual(column(report, "id")["min"], 1)
        self.assertEqual(column(report, "id")["max"], 3)
        self.assertEqual(column(report, "score")["min"], 1.5)
        self.assertEqual(column(report, "score")["max"], 2.0)
        self.assertEqual(column(report, "name")["min"], "ann")
        self.assertEqual(column(report, "name")["max"], "cy")

    def test_columns_in_header_order(self) -> None:
        report = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_null_rate_and_distinct_count(self) -> None:
        text = "x,y\n1,a\n,a\nNA,b\n4,\n"
        report = profile_csv(text)
        x = column(report, "x")
        self.assertEqual(x["null_rate"], 0.5)
        self.assertEqual(x["distinct_count"], 2)
        self.assertEqual((x["min"], x["max"]), (1, 4))
        y = column(report, "y")
        self.assertEqual(y["null_rate"], 0.25)
        self.assertEqual(y["distinct_count"], 2)

    def test_all_null_column(self) -> None:
        c = column(profile_csv("a,b\n1,\n2,\n"), "b")
        self.assertEqual(c["type"], "string")
        self.assertEqual(c["null_rate"], 1.0)
        self.assertEqual(c["distinct_count"], 0)
        self.assertIsNone(c["min"])
        self.assertIsNone(c["max"])

    def test_bool_column_has_no_bounds(self) -> None:
        c = column(profile_csv("f\ntrue\nFalse\n"), "f")
        self.assertEqual(c["type"], "bool")
        self.assertIsNone(c["min"])
        self.assertIsNone(c["max"])

    def test_int_with_float_widens_to_float(self) -> None:
        self.assertEqual(column(profile_csv("v\n1\n2.5\n"), "v")["type"], "float")

    def test_iso_dates(self) -> None:
        text = "d\n2024-01-05\n2023-12-31\n2024-02-29\n"
        c = column(profile_csv(text), "d")
        self.assertEqual(c["type"], "iso_date")
        self.assertEqual(c["min"], "2023-12-31")
        self.assertEqual(c["max"], "2024-02-29")
        self.assertEqual(c["distinct_count"], 3)

    def test_invalid_iso_date_is_string(self) -> None:
        self.assertEqual(
            column(profile_csv("d\n2024-02-30\n2024-02-31\n2024-01-01\n"), "d")["type"], "string"
        )

    def test_majority_type_wins(self) -> None:
        report = profile_csv("v\n1\n2\nx\n")
        self.assertEqual(column(report, "v")["type"], "int")
        self.assertEqual(report["anomalies"]["type_drift"], [
            {"line": 4, "column": "v", "expected_type": "int", "value": "x"},
        ])


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_with_line_numbers(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_blank_lines_are_skipped_but_counted(self) -> None:
        report = profile_csv("a,b\n\n1,2\n3\n")
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"line": 1, "name": "id", "first_index": 0, "index": 2}],
        )

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "null_rate": 0.6667}],
        )

    def test_high_null_threshold_is_configurable(self) -> None:
        text = "a,b\n1,\n2,x\n"
        self.assertEqual(profile_csv(text)["anomalies"]["high_null_columns"], [{"column": "b", "null_rate": 0.5}])
        self.assertEqual(profile_csv(text, high_null_rate=0.6)["anomalies"]["high_null_columns"], [])

    def test_type_drift_line_numbers(self) -> None:
        text = "n,flag\n1,true\nx,true\n3,maybe\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 3, "column": "n", "expected_type": "int", "value": "x"},
                {"line": 4, "column": "flag", "expected_type": "bool", "value": "maybe"},
            ],
        )

    def test_quoted_newline_counts_physical_lines(self) -> None:
        text = 'a,b\n"x\ny",1\n2\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])

    def test_clean_file_has_no_anomalies(self) -> None:
        report = profile_csv("a,b\n1,x\n2,y\n")
        self.assertEqual(report["anomalies"], {
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        })


class TestEmptyAndErrors(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 0)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 2)
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(column(report, "a")["distinct_count"], 0)

    def test_non_string_text_raises(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(None)  # type: ignore[arg-type]

    def test_invalid_threshold_raises(self) -> None:
        for bad in (-0.1, 1.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv("a\n1\n", high_null_rate=bad)
        with self.assertRaises(TypeError):
            profile_csv("a\n1\n", high_null_rate="0.5")  # type: ignore[arg-type]

    def test_output_is_json_serializable_and_deterministic(self) -> None:
        text = "a,b\n1,2024-01-01\n,x\n"
        first = profile_csv(text)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(profile_csv(text), sort_keys=True))


if __name__ == "__main__":
    unittest.main()
