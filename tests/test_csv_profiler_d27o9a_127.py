import json
import unittest

from repo_ready.csv_profiler_d27o9a_127 import dumps_report, profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestMixedTypes(unittest.TestCase):
    def test_column_types_and_bounds(self) -> None:
        text = (
            "id,price,active,created,label\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2,false,2024-03-04,beta\n"
            "3,-0.25,TRUE,2023-12-31,alpha\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual([c["name"] for c in report["columns"]],
                         ["id", "price", "active", "created", "label"])
        self.assertEqual(_col(report, "id")["type"], "int")
        self.assertEqual((_col(report, "id")["min"], _col(report, "id")["max"]), (1, 3))
        self.assertEqual(_col(report, "price")["type"], "float")
        self.assertEqual((_col(report, "price")["min"], _col(report, "price")["max"]), (-0.25, 2.0))
        self.assertEqual(_col(report, "active")["type"], "bool")
        self.assertIsNone(_col(report, "active")["min"])
        self.assertEqual(_col(report, "created")["type"], "iso_date")
        self.assertEqual(
            (_col(report, "created")["min"], _col(report, "created")["max"]),
            ("2023-12-31", "2024-03-04"),
        )
        self.assertEqual(_col(report, "label")["type"], "string")
        self.assertEqual(_col(report, "label")["distinct_count"], 2)
        self.assertEqual(report["issues"], [])

    def test_null_rates_and_distinct_counts(self) -> None:
        text = "a,b\n1,x\n,x\n  ,\n3,y\n"
        report = profile_csv(text, null_threshold=0.9)
        a = _col(report, "a")
        self.assertEqual(a["null_count"], 2)
        self.assertEqual(a["null_rate"], 0.5)
        self.assertEqual(a["distinct_count"], 2)
        self.assertEqual((a["min"], a["max"]), (1, 3))
        b = _col(report, "b")
        self.assertEqual(b["null_count"], 1)
        self.assertEqual(b["distinct_count"], 2)
        self.assertEqual(b["type"], "string")

    def test_mixed_int_and_string_is_string_with_drift(self) -> None:
        text = "v\n1\n2\n3\nfoo\n4\n"
        report = profile_csv(text)
        self.assertEqual(_col(report, "v")["type"], "string")
        self.assertEqual(
            report["issues"],
            [
                {
                    "kind": "type_drift",
                    "line": 5,
                    "column": "v",
                    "column_index": 0,
                    "expected": "numeric",
                    "actual": "string",
                }
            ],
        )

    def test_int_and_float_combine_to_float_without_drift(self) -> None:
        report = profile_csv("n\n1\n2.5\n3\n")
        self.assertEqual(_col(report, "n")["type"], "float")
        self.assertEqual(report["issues"], [])

    def test_type_drift_line_numbers_are_physical(self) -> None:
        text = 'd\n2024-01-01\n"2024-01-02"\n\n2024-13-45\n2024-01-05\n'
        report = profile_csv(text)
        drift = [i for i in report["issues"] if i["kind"] == "type_drift"]
        self.assertEqual([(i["line"], i["actual"]) for i in drift], [(5, "string")])
        self.assertEqual(_col(report, "d")["type"], "string")

    def test_string_majority_skips_drift(self) -> None:
        report = profile_csv("s\nabc\ndef\n12\n")
        self.assertEqual(report["issues"], [])


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_have_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = [i for i in report["issues"] if i["kind"] == "ragged_row"]
        self.assertEqual(
            ragged,
            [
                {"kind": "ragged_row", "line": 3, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(_col(report, "c")["null_count"], 1)

    def test_blank_lines_are_skipped_and_counted_physically(self) -> None:
        text = "a,b\n\n1,2\n\n3\n"
        report = profile_csv(text)
        ragged = [i for i in report["issues"] if i["kind"] == "ragged_row"]
        self.assertEqual([i["line"] for i in ragged], [5])
        self.assertEqual(report["row_count"], 2)

    def test_multiline_quoted_field_reports_start_line(self) -> None:
        text = 'a,b\n"x\ny",1\n2\n'
        report = profile_csv(text)
        ragged = [i for i in report["issues"] if i["kind"] == "ragged_row"]
        self.assertEqual([i["line"] for i in ragged], [4])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reported_on_line_one(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["issues"],
            [
                {
                    "kind": "duplicate_header",
                    "line": 1,
                    "column": "id",
                    "column_index": 2,
                    "first_index": 0,
                }
            ],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])
        self.assertEqual(report["column_count"], 3)


class TestHighNull(unittest.TestCase):
    def test_high_null_column_flagged(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n", null_threshold=0.6)
        high = [i for i in report["issues"] if i["kind"] == "high_null"]
        self.assertEqual(len(high), 1)
        self.assertEqual(high[0]["column"], "b")
        self.assertIsNone(high[0]["line"])
        self.assertEqual(high[0]["null_rate"], round(2 / 3, 6))

    def test_invalid_threshold_rejected(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(
            report,
            {
                "dialect": {"delimiter": ",", "quotechar": '"'},
                "row_count": 0,
                "column_count": 0,
                "columns": [],
                "issues": [],
            },
        )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 2)
        self.assertEqual(_col(report, "a")["null_rate"], 0.0)
        self.assertIsNone(_col(report, "a")["min"])
        self.assertEqual(report["issues"], [])

    def test_only_blank_lines(self) -> None:
        report = profile_csv("\n\n")
        self.assertEqual(report["column_count"], 0)
        self.assertEqual(report["row_count"], 0)


class TestDialect(unittest.TestCase):
    def test_semicolon_detected(self) -> None:
        report = profile_csv("a;b\n1,5;x\n2,5;y\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(_col(report, "a")["type"], "string")
        self.assertEqual(report["column_count"], 2)

    def test_tab_detected(self) -> None:
        report = profile_csv("a\tb\n1\t2\n3\t4\n")
        self.assertEqual(report["dialect"]["delimiter"], "\t")
        self.assertEqual(_col(report, "b")["max"], 4)

    def test_explicit_delimiter_overrides(self) -> None:
        report = profile_csv("a|b\n1,2|3\n", delimiter="|")
        self.assertEqual(report["column_count"], 2)

    def test_invalid_delimiter_rejected(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", delimiter=",,")


class TestIsoDates(unittest.TestCase):
    def test_valid_iso_dates_typed(self) -> None:
        report = profile_csv("d\n2024-02-29\n2023-01-01\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")

    def test_impossible_date_is_string(self) -> None:
        report = profile_csv("d\n2023-02-29\n2023-01-01\n")
        self.assertEqual(_col(report, "d")["type"], "string")

    def test_non_iso_dates_are_strings(self) -> None:
        report = profile_csv("d\n01/02/2024\n01/03/2024\n")
        self.assertEqual(_col(report, "d")["type"], "string")


class TestDeterminism(unittest.TestCase):
    def test_report_is_json_serializable_and_stable(self) -> None:
        text = "b,a,b\n1,x,2\n,y\nz,3.5,4\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(dumps_report(first), dumps_report(second))
        self.assertEqual(json.loads(dumps_report(first)), first)

    def test_non_string_input_rejected(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a\n1\n")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
