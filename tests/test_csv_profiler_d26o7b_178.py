import json
import unittest

from repo_ready.csv_profiler_d26o7b_178 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_mixed_types_are_inferred_per_column(self) -> None:
        text = (
            "i,f,b,d,s\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2,False,2024-02-03,beta\n"
            "3,3.25,TRUE,2024-03-04,gamma\n"
        )
        report = profile_csv(text)
        self.assertEqual(_col(report, "i")["type"], "int")
        self.assertEqual(_col(report, "f")["type"], "float")
        self.assertEqual(_col(report, "b")["type"], "bool")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(_col(report, "s")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_int_counts_as_float_once_column_holds_float(self) -> None:
        text = "v\n1\n2.5\n3\n"
        report = profile_csv(text)
        col = _col(report, "v")
        self.assertEqual(col["type"], "float")
        self.assertEqual(report["anomalies"]["type_drift"], [])
        self.assertEqual(col["min"], 1.0)
        self.assertEqual(col["max"], 3.0)

    def test_most_common_type_decides_and_others_are_drift(self) -> None:
        text = "n\n1\n2\nx\n3\n"
        report = profile_csv(text)
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [{"line": 4, "column": 0, "name": "n", "value": "x",
              "expected_type": "int"}],
        )

    def test_drift_reported_in_short_column(self) -> None:
        text = "n\n1\n2\nx\n"
        report = profile_csv(text)
        self.assertEqual(
            [(d["line"], d["value"]) for d in report["anomalies"]["type_drift"]],
            [(4, "x")],
        )

    def test_int_in_string_column_is_drift(self) -> None:
        text = "s\nab\ncd\nef\n7\n"
        report = profile_csv(text)
        self.assertEqual(_col(report, "s")["type"], "string")
        self.assertEqual(
            [d["line"] for d in report["anomalies"]["type_drift"]], [5]
        )

    def test_null_rate_distinct_and_bounds(self) -> None:
        text = "a,s\n3,b\n,a\n1,b\n2,\n"
        report = profile_csv(text)
        a = _col(report, "a")
        self.assertEqual(a["null_count"], 1)
        self.assertEqual(a["null_rate"], 0.25)
        self.assertEqual(a["distinct_count"], 3)
        self.assertEqual((a["min"], a["max"]), (1, 3))
        s = _col(report, "s")
        self.assertEqual(s["null_count"], 1)
        self.assertEqual(s["distinct_count"], 2)
        self.assertEqual((s["min"], s["max"]), ("a", "b"))

    def test_short_row_counts_missing_cell_as_null(self) -> None:
        text = "a,b\n1,x\n2\n"
        report = profile_csv(text)
        self.assertEqual(_col(report, "b")["null_count"], 1)
        self.assertEqual(report["anomalies"]["ragged_rows"],
                         [{"line": 3, "expected": 2, "actual": 1}])


class TestRaggedRows(unittest.TestCase):
    def test_short_row_reported_with_line(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}],
        )

    def test_long_row_reported_with_line(self) -> None:
        text = "a,b\n1,2,3\n4,5\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 2, "expected": 2, "actual": 3}],
        )

    def test_line_numbers_account_for_quoted_multiline_records(self) -> None:
        text = 'a,b\n"x\ny",1\n5\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 4, "expected": 2, "actual": 1}],
        )

    def test_blank_lines_are_skipped_but_counted_for_line_numbers(self) -> None:
        text = "a,b\n\n1,2\n3\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"]["ragged_rows"][0]["line"], 4)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_names_reported_with_indices(self) -> None:
        text = "id,name,id\n1,a,2\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "indices": [0, 2]}],
        )
        self.assertEqual([c["name"] for c in report["columns"]],
                         ["id", "name", "id"])

    def test_unique_headers_not_reported(self) -> None:
        report = profile_csv("a,b\n1,2\n")
        self.assertEqual(report["anomalies"]["duplicate_headers"], [])


class TestAnomalies(unittest.TestCase):
    def test_high_null_column_flagged(self) -> None:
        text = "a,b\n1,\n2,\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"index": 1, "name": "b", "null_rate": 0.666667}],
        )

    def test_high_null_threshold_is_configurable(self) -> None:
        text = "a,b\n1,\n2,x\n"
        self.assertEqual(profile_csv(text)["anomalies"]["high_null_columns"],
                         [{"index": 1, "name": "b", "null_rate": 0.5}])
        self.assertEqual(
            profile_csv(text, high_null_threshold=0.6)["anomalies"]["high_null_columns"],
            [],
        )


class TestDeterminismAndOrder(unittest.TestCase):
    def test_columns_follow_header_order(self) -> None:
        report = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_report_is_json_serializable_and_repeatable(self) -> None:
        text = "a,b,c\n1,2020-01-01,x\n2.5,2021-06-30,\n,bad,y\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True),
                         json.dumps(second, sort_keys=True))

    def test_bom_and_crlf_are_handled(self) -> None:
        report = profile_csv("\ufeffa,b\r\n1,2\r\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(report["row_count"], 1)


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["anomalies"]["type_drift"], [])
        json.dumps(report)

    def test_only_blank_lines(self) -> None:
        self.assertEqual(profile_csv("\n\n")["columns"], [])

    def test_header_only_has_zero_rate_columns(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_all_empty_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        b = _col(report, "b")
        self.assertEqual(b["null_rate"], 1.0)
        self.assertIsNone(b["min"])
        self.assertIsNone(b["max"])
        self.assertEqual(b["distinct_count"], 0)


class TestIsoDates(unittest.TestCase):
    def test_valid_iso_dates_are_iso_date_with_bounds(self) -> None:
        text = "d\n2024-02-29\n2023-12-31\n2024-01-01\n"
        col = _col(profile_csv(text), "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-12-31", "2024-02-29"))

    def test_impossible_calendar_dates_are_string(self) -> None:
        col = _col(profile_csv("d\n2023-02-30\n2023-02-31\n"), "d")
        self.assertEqual(col["type"], "string")
        self.assertEqual((col["min"], col["max"]), ("2023-02-30", "2023-02-31"))

    def test_impossible_date_is_drift_in_date_column(self) -> None:
        report = profile_csv("d\n2023-01-01\n2023-02-30\n2023-01-02\n")
        self.assertEqual(
            [(d["line"], d["value"]) for d in report["anomalies"]["type_drift"]],
            [(3, "2023-02-30")],
        )


if __name__ == "__main__":
    unittest.main()
