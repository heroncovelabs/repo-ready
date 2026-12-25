import json
import unittest

from repo_ready.csv_profiler_d24e1_269 import profile_csv


def _column(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class TestMixedTypes(unittest.TestCase):
    SAMPLE = (
        "id,price,active,joined,name\n"
        "1,1.5,true,2024-01-02,alice\n"
        "2,2,false,2024-02-03,bob\n"
        ",3.25,true,,\n"
    )

    def test_types_nulls_distinct_and_bounds(self):
        report = profile_csv(self.SAMPLE)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "joined", "name"])

        ident = _column(report, "id")
        self.assertEqual(ident["type"], "int")
        self.assertEqual(ident["null_count"], 1)
        self.assertEqual(ident["null_rate"], 0.3333)
        self.assertEqual(ident["distinct_count"], 2)
        self.assertEqual((ident["min"], ident["max"]), (1, 2))

        price = _column(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual(price["null_count"], 0)
        self.assertEqual((price["min"], price["max"]), (1.5, 3.25))

        active = _column(report, "active")
        self.assertEqual(active["type"], "bool")
        self.assertEqual(active["distinct_count"], 2)
        self.assertIsNone(active["min"])
        self.assertIsNone(active["max"])

        name = _column(report, "name")
        self.assertEqual(name["type"], "string")
        self.assertEqual((name["min"], name["max"]), ("alice", "bob"))
        self.assertEqual(report["issues"], [])

    def test_float_notations_and_nan_inf_are_handled(self):
        report = profile_csv("x\n1e5\n.5\n-2.5\n")
        self.assertEqual(_column(report, "x")["type"], "float")
        self.assertEqual(_column(report, "x")["min"], -2.5)
        self.assertEqual(_column(report, "x")["max"], 100000.0)
        self.assertEqual(_column(profile_csv("x\nnan\n1\n"), "x")["type"], "string")
        self.assertEqual(_column(profile_csv("x\n1e400\n1\n"), "x")["type"], "string")

    def test_negative_int_and_whitespace_are_stripped(self):
        column = _column(profile_csv("n\n -3 \n4\n"), "n")
        self.assertEqual(column["type"], "int")
        self.assertEqual((column["min"], column["max"]), (-3, 4))


class TestISODates(unittest.TestCase):
    def test_iso_dates_bounds(self):
        column = _column(profile_csv("d\n2024-02-29\n2024-03-01\n"), "d")
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2024-02-29", "2024-03-01"))

    def test_invalid_calendar_date_is_string(self):
        column = _column(profile_csv("d\n2024-02-29\n2023-02-29\n"), "d")
        self.assertEqual(column["type"], "string")

    def test_date_with_other_format_is_string(self):
        self.assertEqual(_column(profile_csv("d\n20240101\n"), "d")["type"], "int")
        self.assertEqual(_column(profile_csv("d\n01/02/2024\n"), "d")["type"], "string")


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_have_exact_lines(self):
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        ragged = [i for i in report["issues"] if i["type"] == "ragged_row"]
        self.assertEqual(
            ragged,
            [
                {"type": "ragged_row", "line": 3, "expected": 3, "actual": 2},
                {"type": "ragged_row", "line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)
        self.assertEqual(report["row_count"], 3)

    def test_blank_lines_count_toward_line_numbers(self):
        report = profile_csv("a,b\n\n1\n")
        self.assertEqual(report["row_count"], 1)
        self.assertEqual(
            [i for i in report["issues"] if i["type"] == "ragged_row"],
            [{"type": "ragged_row", "line": 3, "expected": 2, "actual": 1}],
        )

    def test_crlf_line_numbers(self):
        report = profile_csv("a,b\r\n1,2\r\n3\r\n")
        ragged = [i for i in report["issues"] if i["type"] == "ragged_row"]
        self.assertEqual(ragged[0]["line"], 3)

    def test_multiline_quoted_record_reports_start_line(self):
        report = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual(
            [i for i in report["issues"] if i["type"] == "ragged_row"],
            [{"type": "ragged_row", "line": 4, "expected": 2, "actual": 1}],
        )
        self.assertEqual(_column(report, "a")["distinct_count"], 2)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reported_with_indices(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["issues"],
            [{"type": "duplicate_header", "line": 1, "column": "id", "indices": [0, 2]}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])
        self.assertEqual(report["columns"][2]["index"], 2)


class TestTypeDrift(unittest.TestCase):
    def test_drift_cell_reported_with_line(self):
        report = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(
            report["issues"],
            [
                {
                    "type": "type_drift",
                    "line": 4,
                    "column": "n",
                    "expected": "numeric",
                    "actual": "string",
                    "value": "x",
                }
            ],
        )
        self.assertEqual(_column(report, "n")["type"], "string")

    def test_tie_between_groups_is_not_drift(self):
        report = profile_csv("d\n2024-02-29\n2023-02-29\n")
        self.assertEqual(report["issues"], [])


class TestNulls(unittest.TestCase):
    def test_high_null_column_flagged(self):
        report = profile_csv("a,b\n1,\n2,\n")
        self.assertEqual(
            report["issues"],
            [{"type": "high_null", "column": "b", "null_rate": 1.0}],
        )
        self.assertEqual(_column(report, "b")["type"], "string")

    def test_threshold_is_inclusive_and_configurable(self):
        text = "a,b\n1,\n2,x\n"
        self.assertEqual(len(profile_csv(text)["issues"]), 1)
        self.assertEqual(len(profile_csv(text, high_null_threshold=0.5)["issues"]), 1)
        self.assertEqual(profile_csv(text, high_null_threshold=0.6)["issues"], [])
        self.assertEqual(profile_csv(text, high_null_threshold=1)["issues"], [])

    def test_short_row_cells_are_null(self):
        report = profile_csv("a,b\n1\n2,3\n")
        self.assertEqual(_column(report, "b")["null_count"], 1)


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        for text in ("", "\n\n", "   \n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["column_count"], 0)
                self.assertEqual(report["issues"], [])

    def test_header_only(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        column = _column(report, "a")
        self.assertEqual(column["type"], "string")
        self.assertEqual(column["null_rate"], 0.0)
        self.assertEqual(column["distinct_count"], 0)
        self.assertIsNone(column["min"])
        self.assertEqual(report["issues"], [])


class TestDialectAndReport(unittest.TestCase):
    def test_sniffed_semicolon_delimiter(self):
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["column_count"], 2)

    def test_explicit_delimiter(self):
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report["dialect"], {"delimiter": "|", "quotechar": '"'})
        self.assertEqual(report["column_count"], 2)
        self.assertEqual(profile_csv("a,b\n", delimiter=";")["column_count"], 1)

    def test_quoted_delimiter_is_not_split(self):
        report = profile_csv('a,b\n"x,y",2\n', delimiter=",")
        self.assertEqual(_column(report, "a")["distinct_count"], 1)
        self.assertEqual(report["issues"], [])

    def test_report_is_json_serializable_and_deterministic(self):
        text = "id,price,joined\n1,2.5,2024-01-01\n,x,\n3\n"
        first = profile_csv(text)
        self.assertEqual(first, profile_csv(text))
        self.assertEqual(json.loads(json.dumps(first)), first)

    def test_invalid_arguments(self):
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n")
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", delimiter="ab")
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", delimiter="")
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", high_null_threshold=-0.1)
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", high_null_threshold=1.5)
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", high_null_threshold=True)


if __name__ == "__main__":
    unittest.main()
