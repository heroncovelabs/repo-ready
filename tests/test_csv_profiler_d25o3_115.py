import json
import unittest

from repo_ready.csv_profiler_d25o3_115 import CsvProfile, profile_csv


def col(report: CsvProfile, name: str):
    return next(c for c in report.columns if c.name == name)


class TestTypeInference(unittest.TestCase):
    def test_each_type_detected(self) -> None:
        text = "i,f,b,d,s\n1,1.5,true,2024-01-02,hello\n2,2.5,FALSE,2024-03-04,world\n"
        report = profile_csv(text)
        self.assertEqual(
            [c.inferred_type for c in report.columns],
            ["int", "float", "bool", "iso_date", "string"],
        )

    def test_int_counts_as_float_once_column_holds_float(self) -> None:
        report = profile_csv("v\n1\n2.5\n3\n")
        c = col(report, "v")
        self.assertEqual(c.inferred_type, "float")
        self.assertEqual(report.type_drift, ())

    def test_mixed_types_majority_wins_and_minority_is_drift(self) -> None:
        report = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(col(report, "n").inferred_type, "int")
        self.assertEqual(len(report.type_drift), 1)
        drift = report.type_drift[0]
        self.assertEqual((drift.line, drift.column, drift.name), (4, 1, "n"))
        self.assertEqual((drift.expected_type, drift.found_type), ("int", "string"))

    def test_short_column_still_reports_drift(self) -> None:
        report = profile_csv("a\n1\n2\nx\n")
        self.assertEqual([d.line for d in report.type_drift], [4])

    def test_tie_breaks_toward_more_general_type(self) -> None:
        report = profile_csv("a\n1\nx\n")
        self.assertEqual(col(report, "a").inferred_type, "string")
        self.assertEqual(report.type_drift[0].line, 2)

    def test_non_finite_and_overflow_floats_are_strings(self) -> None:
        report = profile_csv("a\n1.0\n2.0\n3.5\n4.0\nnan\ninf\n1e400\n")
        self.assertEqual(col(report, "a").inferred_type, "float")
        self.assertEqual([d.line for d in report.type_drift], [6, 7, 8])

    def test_null_rate_distinct_and_bounds(self) -> None:
        report = profile_csv("a,b\n3,\n1,  \n3,x\n,y\n")
        a = col(report, "a")
        self.assertEqual((a.null_count, a.non_null_count), (1, 3))
        self.assertEqual(a.null_rate, 0.25)
        self.assertEqual(a.distinct_count, 2)
        self.assertEqual((a.min, a.max), (1, 3))
        b = col(report, "b")
        self.assertEqual((b.null_count, b.distinct_count), (2, 2))
        self.assertEqual((b.min, b.max), ("x", "y"))

    def test_float_bounds(self) -> None:
        report = profile_csv("v\n1\n-2.5\n0.25\n")
        self.assertEqual((col(report, "v").min, col(report, "v").max), (-2.5, 1.0))


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_line_numbers(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            [(r.line, r.expected_fields, r.found_fields) for r in report.ragged_rows],
            [(3, 3, 2), (4, 3, 4)],
        )

    def test_missing_fields_count_as_nulls(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n")
        self.assertEqual(col(report, "b").null_count, 1)

    def test_ragged_row_line_number_with_quoted_newline(self) -> None:
        report = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual([r.line for r in report.ragged_rows], [4])

    def test_blank_lines_are_not_ragged_or_rows(self) -> None:
        report = profile_csv("a,b\n1,2\n\n3,4\n")
        self.assertEqual(report.ragged_rows, ())
        self.assertEqual(report.row_count, 2)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_names_reported_with_positions(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(len(report.duplicate_headers), 1)
        dup = report.duplicate_headers[0]
        self.assertEqual(dup.name, "id")
        self.assertEqual(dup.columns, (1, 3))

    def test_duplicate_columns_still_profiled_in_order(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual([(c.index, c.name) for c in report.columns], [(1, "id"), (2, "name"), (3, "id")])

    def test_unique_headers_have_no_duplicates(self) -> None:
        self.assertEqual(profile_csv("a,b\n1,2\n").duplicate_headers, ())


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report.columns, ())
        self.assertEqual(report.row_count, 0)
        self.assertEqual(report.ragged_rows, ())
        self.assertEqual(report.type_drift, ())

    def test_only_blank_lines(self) -> None:
        report = profile_csv("\n\n\n")
        self.assertEqual(report.columns, ())
        self.assertEqual(report.row_count, 0)

    def test_header_only_has_zero_rate_and_no_bounds(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report.row_count, 0)
        a = col(report, "a")
        self.assertEqual((a.null_rate, a.inferred_type, a.min, a.max), (0.0, "string", None, None))

    def test_all_null_column_is_not_high_null_with_no_rows(self) -> None:
        self.assertEqual(profile_csv("a\n").high_null_columns, ())


class TestIsoDates(unittest.TestCase):
    def test_iso_dates_detected_with_min_max(self) -> None:
        report = profile_csv("d\n2024-02-29\n2023-12-31\n")
        d = col(report, "d")
        self.assertEqual(d.inferred_type, "iso_date")
        self.assertEqual((d.min, d.max), ("2023-12-31", "2024-02-29"))

    def test_invalid_calendar_date_is_string(self) -> None:
        report = profile_csv("d\n2023-02-29\n2023-01-01\n2023-01-02\n")
        self.assertEqual(col(report, "d").inferred_type, "iso_date")
        self.assertEqual([d.line for d in report.type_drift], [2])

    def test_non_iso_date_format_is_drift(self) -> None:
        report = profile_csv("d\n2024-01-01\n01/02/2024\n2024-01-03\n")
        self.assertEqual(col(report, "d").inferred_type, "iso_date")
        self.assertEqual([(d.line, d.found_type) for d in report.type_drift], [(3, "string")])


class TestHighNull(unittest.TestCase):
    def test_high_null_columns_detected(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(report.high_null_columns, ("b",))

    def test_threshold_is_configurable(self) -> None:
        report = profile_csv("a,b\n1,\n2,x\n", high_null_threshold=0.9)
        self.assertEqual(report.high_null_columns, ())


class TestDialectAndDeterminism(unittest.TestCase):
    def test_semicolon_delimiter_sniffed(self) -> None:
        report = profile_csv("a;b;c\n1;2;3\n")
        self.assertEqual(report.dialect.delimiter, ";")
        self.assertEqual(len(report.columns), 3)

    def test_explicit_delimiter_overrides(self) -> None:
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report.dialect.delimiter, "|")

    def test_invalid_threshold_rejected(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)

    def test_json_serializable_and_deterministic(self) -> None:
        text = "z,a,m\n1,x,2024-01-01\n,y,\n3,x,2024-01-05\n"
        first = json.dumps(profile_csv(text).to_dict(), sort_keys=True)
        second = json.dumps(profile_csv(text).to_dict(), sort_keys=True)
        self.assertEqual(first, second)
        report = profile_csv(text).to_dict()
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3])

    def test_anomalies_section_shape(self) -> None:
        report = profile_csv("a,a\n1,2\n3\n")
        anomalies = profile_csv("a,a\n1,2\n3\n").to_dict()["anomalies"]
        self.assertEqual(anomalies["ragged_rows"], [{"line": 3, "expected_fields": 2, "found_fields": 1}])
        self.assertEqual(anomalies["duplicate_headers"], [{"name": "a", "columns": [1, 2]}])
        self.assertEqual(len(report.columns), 2)


if __name__ == "__main__":
    unittest.main()
