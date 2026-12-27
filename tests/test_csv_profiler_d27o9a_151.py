import json
import unittest

from repo_ready.csv_profiler_d27o9a_151 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = (
            "id,score,flag,day,label\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,,false,2024-03-04,beta\n"
            "3,2.25,TRUE,2024-01-02,alpha\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual(
            [c["name"] for c in report["columns"]],
            ["id", "score", "flag", "day", "label"],
        )
        ident = _col(report, "id")
        self.assertEqual(ident["type"], "int")
        self.assertEqual((ident["min"], ident["max"]), (1, 3))
        self.assertEqual(ident["distinct_count"], 3)
        self.assertEqual(ident["null_count"], 0)
        score = _col(report, "score")
        self.assertEqual(score["type"], "float")
        self.assertEqual(score["null_count"], 1)
        self.assertEqual(score["null_rate"], 0.3333)
        self.assertEqual((score["min"], score["max"]), (1.5, 2.25))
        flag = _col(report, "flag")
        self.assertEqual(flag["type"], "bool")
        self.assertEqual((flag["min"], flag["max"]), (None, None))
        self.assertEqual(flag["distinct_count"], 3)
        day = _col(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2024-01-02", "2024-03-04"))
        self.assertEqual(day["distinct_count"], 2)
        label = _col(report, "label")
        self.assertEqual(label["type"], "string")
        self.assertEqual((label["min"], label["max"]), ("alpha", "beta"))
        self.assertEqual(report["type_drift"], [])
        self.assertEqual(report["ragged_rows"], [])

    def test_int_and_float_widen_to_float(self) -> None:
        report = profile_csv("v\n1\n2.5\n")
        self.assertEqual(_col(report, "v")["type"], "float")
        self.assertEqual(report["type_drift"], [])

    def test_mixed_int_and_string_is_string(self) -> None:
        report = profile_csv("v\n1\nabc\n")
        self.assertEqual(_col(report, "v")["type"], "string")

    def test_all_null_column_is_string_with_no_bounds(self) -> None:
        report = profile_csv("a,b\n1,\n2,  \n")
        empty = _col(report, "b")
        self.assertEqual(empty["type"], "string")
        self.assertEqual(empty["null_count"], 2)
        self.assertEqual(empty["null_rate"], 1.0)
        self.assertEqual(empty["distinct_count"], 0)
        self.assertEqual((empty["min"], empty["max"]), (None, None))

    def test_header_names_are_stripped(self) -> None:
        report = profile_csv(" a , b \n1,2\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_crlf_line_endings(self) -> None:
        report = profile_csv("a,b\r\n1,2\r\n3,4\r\n")
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(_col(report, "a")["max"], 3)


class TestIsoDates(unittest.TestCase):
    def test_valid_iso_dates(self) -> None:
        report = profile_csv("d\n2024-02-29\n2024-03-01\n")
        column = _col(report, "d")
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2024-02-29", "2024-03-01"))

    def test_impossible_date_is_string(self) -> None:
        report = profile_csv("d\n2023-02-29\n")
        self.assertEqual(_col(report, "d")["type"], "string")

    def test_compact_digits_are_int_not_date(self) -> None:
        report = profile_csv("d\n20240101\n")
        self.assertEqual(_col(report, "d")["type"], "int")


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_have_exact_lines(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n4,5,6\n")
        self.assertEqual(
            report["ragged_rows"],
            [
                {"line": 3, "expected": 2, "found": 1},
                {"line": 4, "expected": 2, "found": 3},
            ],
        )
        self.assertEqual(_col(report, "b")["null_count"], 1)

    def test_ragged_line_numbers_after_quoted_newline(self) -> None:
        report = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual(report["ragged_rows"], [{"line": 4, "expected": 2, "found": 1}])

    def test_blank_lines_are_skipped_but_counted_in_lines(self) -> None:
        report = profile_csv("a,b\n\n1,2\n\n3\n")
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["ragged_rows"], [{"line": 5, "expected": 2, "found": 1}])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id\n1,x,2\n")
        self.assertEqual(
            report["duplicate_headers"],
            [{"name": "id", "line": 1, "indexes": [0, 2]}],
        )
        self.assertEqual(report["column_count"], 3)

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,\n3,4\n"
        self.assertEqual(profile_csv(text)["high_null_columns"], ["b"])
        self.assertEqual(profile_csv(text, null_threshold=0.7)["high_null_columns"], [])

    def test_high_null_threshold_is_inclusive(self) -> None:
        text = "a,b\n1,\n2,4\n"
        self.assertEqual(profile_csv(text, null_threshold=0.5)["high_null_columns"], ["b"])

    def test_type_drift_has_exact_line(self) -> None:
        report = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(
            report["type_drift"],
            [
                {
                    "line": 4,
                    "index": 0,
                    "column": "n",
                    "expected": "int",
                    "found": "string",
                    "value": "x",
                }
            ],
        )

    def test_text_column_with_one_number_has_no_drift(self) -> None:
        report = profile_csv("t\na\nb\n1\n")
        self.assertEqual(report["type_drift"], [])

    def test_drift_is_sorted_by_line_then_column(self) -> None:
        report = profile_csv("a,b\n1,2024-01-01\n2,2024-01-02\nx,y\n3,2024-01-03\n")
        self.assertEqual(
            [(d["line"], d["column"]) for d in report["type_drift"]],
            [(4, "a"), (4, "b")],
        )


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["ragged_rows"], [])
        self.assertEqual(report["duplicate_headers"], [])
        self.assertEqual(report["high_null_columns"], [])
        self.assertEqual(report["type_drift"], [])

    def test_only_blank_lines(self) -> None:
        self.assertEqual(profile_csv("\n\n")["columns"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 2)
        column = _col(report, "a")
        self.assertEqual(column["type"], "string")
        self.assertEqual(column["null_rate"], 0.0)
        self.assertEqual(column["distinct_count"], 0)
        self.assertEqual((column["min"], column["max"]), (None, None))


class TestDialectAndReport(unittest.TestCase):
    def test_semicolon_delimiter_is_sniffed(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["delimiter"], ";")
        self.assertEqual(report["column_count"], 2)

    def test_tab_delimiter_is_sniffed(self) -> None:
        report = profile_csv("a\tb\n1\t2\n")
        self.assertEqual(report["delimiter"], "\t")

    def test_default_delimiter_is_comma(self) -> None:
        self.assertEqual(profile_csv("x\n1\n")["delimiter"], ",")

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report["delimiter"], "|")
        self.assertEqual(report["column_count"], 2)

    def test_invalid_delimiter(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", delimiter="")
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", delimiter=",,")

    def test_invalid_text_type(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n1,2\n")  # type: ignore[arg-type]

    def test_invalid_null_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=-0.1)

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "id,v,d\n1,1.5,2024-01-01\n2,,x\n1,2,2024-01-03\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(json.dumps(first)), first)
        self.assertEqual([c["index"] for c in first["columns"]], [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
