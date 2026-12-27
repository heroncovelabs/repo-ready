import json
import unittest

from repo_ready.csv_profiler_d27o10c_113 import profile_csv

SAMPLE = (
    "id,name,price,active,joined\n"
    "1,alpha,2.5,true,2024-01-05\n"
    "2,beta,3,false,2024-02-10\n"
    "3,,4.25,yes,2023-12-31\n"
)


def column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


class TestColumnTypes(unittest.TestCase):
    def test_mixed_types_inferred(self) -> None:
        report = profile_csv(SAMPLE)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [c["name"] for c in report["columns"]],
            ["id", "name", "price", "active", "joined"],
        )
        self.assertEqual(column(report, "id")["type"], "int")
        self.assertEqual(column(report, "name")["type"], "string")
        self.assertEqual(column(report, "price")["type"], "float")
        self.assertEqual(column(report, "active")["type"], "bool")
        self.assertEqual(column(report, "joined")["type"], "iso_date")

    def test_null_rate_and_distinct_count(self) -> None:
        name = column(profile_csv(SAMPLE), "name")
        self.assertEqual(name["null_count"], 1)
        self.assertEqual(name["null_rate"], round(1 / 3, 6))
        self.assertEqual(name["distinct_count"], 2)

    def test_numeric_bounds(self) -> None:
        report = profile_csv(SAMPLE)
        self.assertEqual(column(report, "id")["min"], 1)
        self.assertEqual(column(report, "id")["max"], 3)
        self.assertEqual(column(report, "price")["min"], 2.5)
        self.assertEqual(column(report, "price")["max"], 4.25)

    def test_string_bounds_are_lexical(self) -> None:
        name = column(profile_csv(SAMPLE), "name")
        self.assertEqual(name["min"], "alpha")
        self.assertEqual(name["max"], "beta")

    def test_iso_date_bounds(self) -> None:
        joined = column(profile_csv(SAMPLE), "joined")
        self.assertEqual(joined["min"], "2023-12-31")
        self.assertEqual(joined["max"], "2024-02-10")

    def test_bool_bounds(self) -> None:
        active = column(profile_csv(SAMPLE), "active")
        self.assertEqual(active["min"], False)
        self.assertEqual(active["max"], True)

    def test_bool_is_case_insensitive(self) -> None:
        active = column(profile_csv("v\nTRUE\nfalse\n"), "v")
        self.assertEqual(active["type"], "bool")
        self.assertEqual(active["min"], False)
        self.assertEqual(active["max"], True)

    def test_int_column_with_one_float_is_float(self) -> None:
        report = profile_csv("v\n1\n2.5\n")
        self.assertEqual(column(report, "v")["type"], "float")

    def test_bool_values_are_bool_not_int(self) -> None:
        self.assertEqual(column(profile_csv("v\n1\n0\n"), "v")["type"], "bool")

    def test_all_null_column(self) -> None:
        col = column(profile_csv("a,b\n1,\n2,\n", high_null_threshold=1.0), "b")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_count"], 2)
        self.assertEqual(col["null_rate"], 1.0)
        self.assertEqual(col["distinct_count"], 0)
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        first = profile_csv(SAMPLE)
        second = profile_csv(SAMPLE)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(json.dumps(first)), first)

    def test_custom_delimiter_and_dialect_info(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n", dialect=";")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(column(report, "a")["type"], "int")
        self.assertEqual(report["dialect"]["quotechar"], '"')

    def test_crlf_line_terminator_detected(self) -> None:
        self.assertEqual(profile_csv("a\r\n1\r\n")["dialect"]["lineterminator"], "\r\n")
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["lineterminator"], "\n")


class TestIssues(unittest.TestCase):
    def test_ragged_rows_with_exact_lines(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        ragged = [i for i in report["issues"] if i["kind"] == "ragged_row"]
        self.assertEqual([i["line"] for i in ragged], [3, 4])
        self.assertEqual(ragged[0]["detail"], "expected 3 fields, found 2")
        self.assertEqual(ragged[1]["detail"], "expected 3 fields, found 4")
        self.assertEqual(report["row_count"], 1)

    def test_ragged_last_line_without_trailing_newline(self) -> None:
        report = profile_csv("a,b\n1,2\n3")
        ragged = [i for i in report["issues"] if i["kind"] == "ragged_row"]
        self.assertEqual([i["line"] for i in ragged], [3])
        self.assertEqual(report["row_count"], 1)

    def test_ragged_line_numbers_account_for_quoted_newlines(self) -> None:
        report = profile_csv('a,b\n"x\ny",1\n2\n')
        ragged = [i for i in report["issues"] if i["kind"] == "ragged_row"]
        self.assertEqual([i["line"] for i in ragged], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        dup = [i for i in report["issues"] if i["kind"] == "duplicate_header"]
        self.assertEqual(len(dup), 1)
        self.assertEqual(dup[0]["line"], 1)
        self.assertEqual(
            dup[0]["detail"], "header 'id' repeats column 1 at column 3"
        )

    def test_type_drift_with_exact_line(self) -> None:
        report = profile_csv("n\n1\n2\nabc\n4\n")
        drift = [i for i in report["issues"] if i["kind"] == "type_drift"]
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(column(report, "n")["max"], 4)

    def test_dominant_type_ignores_one_stray_value_for_bounds(self) -> None:
        report = profile_csv("n\n1\n2\n3\n4\nabc\n")
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(column(report, "n")["max"], 4)
        self.assertEqual(column(report, "n")["min"], 1)

    def test_no_type_drift_in_string_column(self) -> None:
        report = profile_csv("s\nabc\n1\n")
        self.assertFalse([i for i in report["issues"] if i["kind"] == "type_drift"])

    def test_high_null_column_flagged(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n", high_null_threshold=0.6)
        flagged = [i for i in report["issues"] if i["kind"] == "high_null_column"]
        self.assertEqual(len(flagged), 1)
        self.assertEqual(flagged[0]["line"], 1)
        self.assertIn("'b'", flagged[0]["detail"])

    def test_high_null_threshold_boundary_is_inclusive(self) -> None:
        text = "a,b\n,1\n2,2\n"
        at = profile_csv(text, high_null_threshold=0.5)
        above = profile_csv(text, high_null_threshold=0.51)
        self.assertEqual(
            [i["detail"] for i in at["issues"] if i["kind"] == "high_null_column"],
            ["column 'a' null rate 0.500 >= 0.500"],
        )
        self.assertFalse([i for i in above["issues"] if i["kind"] == "high_null_column"])

    def test_issues_sorted_by_line(self) -> None:
        report = profile_csv("n,m\n1,2\nx,3\n4\n")
        lines = [i["line"] for i in report["issues"]]
        self.assertEqual(lines, sorted(lines))


class TestEdgeCases(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["issues"], [])

    def test_whitespace_only_text(self) -> None:
        self.assertEqual(profile_csv("   \n\n")["columns"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(column(report, "a")["null_rate"], 0.0)

    def test_blank_lines_are_skipped(self) -> None:
        report = profile_csv("a\n1\n\n2\n")
        self.assertEqual(report["row_count"], 2)
        self.assertFalse(report["issues"])

    def test_iso_date_rejects_invalid_dates(self) -> None:
        report = profile_csv("d\n2024-02-30\n2024-02-29\n")
        self.assertEqual(column(report, "d")["type"], "string")

    def test_iso_date_leap_day_accepted(self) -> None:
        report = profile_csv("d\n2024-02-29\n2023-01-01\n")
        self.assertEqual(column(report, "d")["type"], "iso_date")
        self.assertEqual(column(report, "d")["min"], "2023-01-01")

    def test_invalid_text_type(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a\n1\n")  # type: ignore[arg-type]

    def test_invalid_threshold(self) -> None:
        for bad in (-0.1, 1.1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv("a\n1\n", high_null_threshold=bad)
        with self.assertRaises(TypeError):
            profile_csv("a\n1\n", high_null_threshold=True)  # type: ignore[arg-type]

    def test_invalid_dialect(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", dialect="ab")
        with self.assertRaises(TypeError):
            profile_csv("a\n1\n", dialect=3)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
