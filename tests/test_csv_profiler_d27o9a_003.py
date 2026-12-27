import json
import unittest

from repo_ready.csv_profiler_d27o9a_003 import (
    CsvProfile,
    classify_value,
    profile_csv,
)


def column(report: CsvProfile, name: str):
    matches = [c for c in report.columns if c.name == name]
    assert len(matches) == 1, name
    return matches[0]


class TestClassifyValue(unittest.TestCase):
    def test_each_type(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-7"), "int")
        self.assertEqual(classify_value("1.5"), "float")
        self.assertEqual(classify_value("1e3"), "float")
        self.assertEqual(classify_value("True"), "bool")
        self.assertEqual(classify_value("false"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("hello"), "string")

    def test_invalid_dates_and_non_finite_are_not_typed(self) -> None:
        self.assertEqual(classify_value("2024-02-30"), "string")
        self.assertEqual(classify_value("2024-1-01"), "string")
        self.assertEqual(classify_value("nan"), "string")
        self.assertEqual(classify_value("inf"), "string")
        self.assertEqual(classify_value("1e999"), "string")


class TestMixedTypes(unittest.TestCase):
    def test_int_column_and_min_max(self) -> None:
        report = profile_csv("a,b\n1,x\n5,y\n3,x\n")
        a = column(report, "a")
        self.assertEqual(a.inferred_type, "int")
        self.assertEqual((a.min, a.max), (1, 5))
        self.assertEqual(a.non_null, 3)
        self.assertEqual(a.distinct, 3)
        self.assertEqual(report.type_drift, ())

    def test_int_counts_as_float_once_float_present(self) -> None:
        report = profile_csv("v\n1\n2\n1.5\n")
        v = column(report, "v")
        self.assertEqual(v.inferred_type, "float")
        self.assertEqual((v.min, v.max), (1.0, 2.0))
        self.assertEqual(report.type_drift, ())

    def test_short_column_drift_is_reported(self) -> None:
        # Four data rows: the single "x" is drift, not a minimum-share matter.
        report = profile_csv("n\n1\n2\nx\n3\n")
        n = column(report, "n")
        self.assertEqual(n.inferred_type, "int")
        self.assertEqual(len(report.type_drift), 1)
        drift = report.type_drift[0]
        self.assertEqual((drift.line, drift.name, drift.expected, drift.actual), (4, "n", "int", "string"))

    def test_two_row_drift_on_majority_type(self) -> None:
        report = profile_csv("n\n1\nx\n")
        # Tie between int and string resolves to string, so "1" drifts.
        self.assertEqual(column(report, "n").inferred_type, "string")
        self.assertEqual([d.line for d in report.type_drift], [2])
        self.assertEqual(report.type_drift[0].actual, "int")

    def test_float_column_flags_non_numeric_cell(self) -> None:
        report = profile_csv("p\n1.5\n2.5\nabc\n3\n")
        self.assertEqual(column(report, "p").inferred_type, "float")
        self.assertEqual([(d.line, d.actual) for d in report.type_drift], [(4, "string")])

    def test_bool_column_has_no_bounds_and_flags_drift(self) -> None:
        report = profile_csv("flag\ntrue\nFalse\nmaybe\ntrue\n")
        flag = column(report, "flag")
        self.assertEqual(flag.inferred_type, "bool")
        self.assertIsNone(flag.min)
        self.assertIsNone(flag.max)
        self.assertEqual([d.line for d in report.type_drift], [4])

    def test_string_bounds_are_lexicographic(self) -> None:
        report = profile_csv("s\nbanana\napple\ncherry\n")
        s = column(report, "s")
        self.assertEqual(s.inferred_type, "string")
        self.assertEqual((s.min, s.max), ("apple", "cherry"))

    def test_null_rates_and_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,  \n4,z\n")
        b = column(report, "b")
        self.assertEqual(b.nulls, 3)
        self.assertEqual(b.non_null, 1)
        self.assertEqual(b.null_rate, 0.75)
        self.assertEqual(column(report, "a").nulls, 0)
        self.assertEqual(report.high_null_columns, ("b",))

    def test_null_rate_exactly_at_threshold_is_not_high(self) -> None:
        report = profile_csv("a,b\n1,\n2,x\n")
        self.assertEqual(column(report, "b").null_rate, 0.5)
        self.assertEqual(report.high_null_columns, ())

    def test_high_null_threshold_is_configurable(self) -> None:
        text = "a,b\n1,\n2,x\n"
        self.assertEqual(profile_csv(text, high_null_threshold=0.4).high_null_columns, ("b",))

    def test_distinct_counts_ignore_nulls(self) -> None:
        report = profile_csv('c\nx\nx\n""\ny\n')
        c = column(report, "c")
        self.assertEqual(report.row_count, 4)
        self.assertEqual(c.distinct, 2)
        self.assertEqual(c.nulls, 1)


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_line_numbers(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            [(r.line, r.expected, r.actual) for r in report.ragged_rows],
            [(3, 3, 2), (4, 3, 4)],
        )

    def test_missing_cells_count_as_nulls(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n")
        self.assertEqual(column(report, "c").nulls, 1)
        self.assertEqual(column(report, "c").null_rate, 0.5)

    def test_extra_cells_do_not_affect_profile(self) -> None:
        report = profile_csv("a\n1\n2,zzz\n")
        self.assertEqual(column(report, "a").inferred_type, "int")
        self.assertEqual(report.type_drift, ())
        self.assertEqual(len(report.ragged_rows), 1)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicates_reported_with_indices(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(len(report.duplicate_headers), 1)
        dup = report.duplicate_headers[0]
        self.assertEqual(dup.name, "id")
        self.assertEqual(dup.indices, (0, 2))

    def test_columns_still_profiled_by_position(self) -> None:
        report = profile_csv("id,name,id\n1,a,x\n2,b,3\n")
        self.assertEqual([c.index for c in report.columns], [0, 1, 2])
        self.assertEqual(report.columns[0].inferred_type, "int")
        # Column 2 holds "x" and "3" (a tie), so the tie resolves to string.
        self.assertEqual(report.columns[2].inferred_type, "string")
        self.assertEqual([(d.line, d.index) for d in report.type_drift], [(3, 2)])

    def test_no_duplicates_when_unique(self) -> None:
        self.assertEqual(profile_csv("a,b\n1,2\n").duplicate_headers, ())


class TestEmptyInputs(unittest.TestCase):
    def test_empty_string(self) -> None:
        report = profile_csv("")
        self.assertEqual(report.row_count, 0)
        self.assertEqual(report.columns, ())
        self.assertEqual(report.type_drift, ())
        self.assertEqual(report.ragged_rows, ())

    def test_blank_lines_only(self) -> None:
        report = profile_csv("\n\n\n")
        self.assertEqual(report.row_count, 0)
        self.assertEqual(report.columns, ())

    def test_header_only_has_no_types_or_null_flags(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report.row_count, 0)
        self.assertEqual([c.name for c in report.columns], ["a", "b"])
        self.assertIsNone(report.columns[0].inferred_type)
        self.assertEqual(report.columns[0].null_rate, 0.0)
        self.assertEqual(report.high_null_columns, ())

    def test_all_null_column_has_no_type(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        self.assertIsNone(column(report, "b").inferred_type)
        self.assertEqual(column(report, "b").null_rate, 1.0)
        self.assertEqual(report.high_null_columns, ("b",))

    def test_blank_lines_are_not_rows(self) -> None:
        report = profile_csv("a\n\n1\n\n2\n")
        self.assertEqual(report.row_count, 2)
        self.assertEqual(report.ragged_rows, ())

    def test_non_string_input_rejected(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(None)  # type: ignore[arg-type]


class TestIsoDates(unittest.TestCase):
    def test_date_column_bounds_and_type(self) -> None:
        report = profile_csv("when\n2024-01-15\n2023-12-31\n2024-02-29\n")
        when = column(report, "when")
        self.assertEqual(when.inferred_type, "iso_date")
        self.assertEqual((when.min, when.max), ("2023-12-31", "2024-02-29"))
        self.assertEqual(report.type_drift, ())

    def test_impossible_date_is_string_drift(self) -> None:
        report = profile_csv("when\n2024-01-15\n2024-02-30\n2024-03-01\n")
        self.assertEqual(column(report, "when").inferred_type, "iso_date")
        self.assertEqual([(d.line, d.actual) for d in report.type_drift], [(3, "string")])

    def test_datetime_with_time_is_not_iso_date(self) -> None:
        report = profile_csv("t\n2024-01-15\n2024-01-16T10:00:00\n2024-01-17\n")
        self.assertEqual(column(report, "t").inferred_type, "iso_date")
        self.assertEqual([d.line for d in report.type_drift], [3])


class TestLineNumbersAndQuoting(unittest.TestCase):
    def test_multiline_quoted_field_reports_record_start_line(self) -> None:
        text = 'a,b\n"line one\nline two",1\n2,oops\n3,4\n'
        report = profile_csv(text)
        self.assertEqual(report.row_count, 3)
        # Record 1 starts on line 2 and spans lines 2-3, so its string drifts
        # from column "a" (ints on lines 3-4) at line 2; "oops" is on line 4.
        b = column(report, "b")
        self.assertEqual(b.inferred_type, "int")
        self.assertEqual([(d.line, d.name) for d in report.type_drift], [(2, "a"), (4, "b")])

    def test_blank_line_shifts_line_numbers(self) -> None:
        report = profile_csv("a\n\n1\nx\n1\n")
        self.assertEqual([d.line for d in report.type_drift], [4])

    def test_crlf_line_endings(self) -> None:
        report = profile_csv("a,b\r\n1,2\r\n3,z\r\n")
        self.assertEqual(column(report, "b").inferred_type, "string")
        self.assertEqual(report.row_count, 2)

    def test_custom_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n", delimiter=";")
        self.assertEqual([c.name for c in report.columns], ["a", "b"])
        self.assertEqual(column(report, "a").inferred_type, "int")


class TestDeterministicJson(unittest.TestCase):
    TEXT = "id,when,score,id\n1,2024-01-01,1.5,a\n2,2024-01-02,x,b\n,2024-01-03,2.5\n"

    def test_json_round_trip_and_stable(self) -> None:
        first = json.dumps(profile_csv(self.TEXT).to_dict(), sort_keys=True)
        second = json.dumps(profile_csv(self.TEXT).to_dict(), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first)["row_count"], 3)

    def test_columns_in_header_order(self) -> None:
        data = profile_csv(self.TEXT).to_dict()
        self.assertEqual([c["index"] for c in data["columns"]], [0, 1, 2, 3])
        self.assertEqual([c["name"] for c in data["columns"]], ["id", "when", "score", "id"])

    def test_anomaly_section_content(self) -> None:
        anomalies = profile_csv(self.TEXT).to_dict()["anomalies"]
        self.assertEqual(anomalies["ragged_rows"], [{"line": 4, "expected": 4, "actual": 3}])
        self.assertEqual(anomalies["duplicate_headers"], [{"name": "id", "indices": [0, 3]}])
        self.assertEqual(anomalies["type_drift"][0]["line"], 3)
        self.assertEqual(anomalies["type_drift"][0]["actual"], "string")
        self.assertEqual(anomalies["high_null_columns"], [])


if __name__ == "__main__":
    unittest.main()
