import json
import unittest

from repo_ready.csv_profiler_d26o7b_139 import profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


def _anoms(report, kind):
    return [a for a in report["anomalies"] if a["type"] == kind]


class TestTypeInference(unittest.TestCase):
    def test_mixed_types_per_column(self):
        text = (
            "i,f,b,d,s\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2,False,2024-02-03,beta\n"
            "3,3.25,TRUE,2024-03-04,gamma\n"
        )
        r = profile_csv(text)
        self.assertEqual(_col(r, "i")["type"], "int")
        self.assertEqual(_col(r, "f")["type"], "float")
        self.assertEqual(_col(r, "b")["type"], "bool")
        self.assertEqual(_col(r, "d")["type"], "iso_date")
        self.assertEqual(_col(r, "s")["type"], "string")
        self.assertEqual(r["anomalies"], [])

    def test_int_counts_as_float_once_float_present(self):
        r = profile_csv("v\n1\n2.5\n3\n")
        col = _col(r, "v")
        self.assertEqual(col["type"], "float")
        self.assertEqual(col["min"], 1.0)
        self.assertEqual(col["max"], 3.0)
        self.assertEqual(_anoms(r, "type_drift"), [])

    def test_null_rate_distinct_and_bounds(self):
        r = profile_csv("n,s\n5,b\n,a\n-2,b\n  ,\n")
        n = _col(r, "n")
        self.assertEqual(n["null_count"], 2)
        self.assertEqual(n["null_rate"], 0.5)
        self.assertEqual(n["distinct_count"], 2)
        self.assertEqual((n["min"], n["max"]), (-2, 5))
        s = _col(r, "s")
        self.assertEqual(s["null_count"], 1)
        self.assertEqual(s["distinct_count"], 2)
        self.assertEqual((s["min"], s["max"]), ("a", "b"))

    def test_all_null_column_is_string_with_no_bounds(self):
        r = profile_csv("a,b\n1,\n2,\n")
        b = _col(r, "b")
        self.assertEqual(b["type"], "string")
        self.assertEqual(b["null_rate"], 1.0)
        self.assertIsNone(b["min"])
        self.assertIsNone(b["max"])


class TestTypeDrift(unittest.TestCase):
    def test_minority_cell_in_short_column_is_drift(self):
        r = profile_csv("col\n1\n2\nx\n3\n")
        self.assertEqual(_col(r, "col")["type"], "int")
        drift = _anoms(r, "type_drift")
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["value"], "x")
        self.assertEqual(drift[0]["expected_type"], "int")
        self.assertEqual(drift[0]["actual_type"], "string")

    def test_drift_line_numbers_skip_blank_lines(self):
        r = profile_csv("col\n\n1\n\n2\nx\n")
        drift = _anoms(r, "type_drift")
        self.assertEqual([a["line"] for a in drift], [6])

    def test_float_column_flags_non_numeric_only(self):
        r = profile_csv("v\n1.0\n2\nnope\n")
        self.assertEqual(_col(r, "v")["type"], "float")
        drift = _anoms(r, "type_drift")
        self.assertEqual([(a["line"], a["value"]) for a in drift], [(4, "nope")])

    def test_date_column_drift(self):
        r = profile_csv("d\n2024-01-01\n2024-01-02\n2024-13-01\n")
        self.assertEqual(_col(r, "d")["type"], "iso_date")
        drift = _anoms(r, "type_drift")
        self.assertEqual([(a["line"], a["actual_type"]) for a in drift], [(4, "string")])

    def test_tie_resolved_by_first_seen(self):
        r = profile_csv("c\nabc\n1\n")
        self.assertEqual(_col(r, "c")["type"], "string")
        self.assertEqual([a["line"] for a in _anoms(r, "type_drift")], [3])

    def test_quoted_multiline_record_reports_start_line(self):
        r = profile_csv('a,b\n"x\ny",1\n2,zz\n')
        self.assertEqual(_col(r, "b")["type"], "int")
        drift = [a for a in _anoms(r, "type_drift") if a["column"] == "b"]
        self.assertEqual([(a["line"], a["value"]) for a in drift], [(4, "zz")])


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_line(self):
        r = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        ragged = _anoms(r, "ragged_row")
        self.assertEqual(
            [(a["line"], a["expected"], a["actual"]) for a in ragged],
            [(3, 3, 2), (4, 3, 4)],
        )

    def test_missing_cells_count_as_null(self):
        r = profile_csv("a,b\n1,2\n3\n")
        self.assertEqual(_col(r, "b")["null_count"], 1)
        self.assertEqual(r["row_count"], 2)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reported(self):
        r = profile_csv("id,name,id\n1,a,2\n")
        dups = _anoms(r, "duplicate_header")
        self.assertEqual(len(dups), 1)
        self.assertEqual(dups[0]["name"], "id")
        self.assertEqual(dups[0]["line"], 1)
        self.assertEqual(dups[0]["columns"], [1, 3])
        self.assertEqual([c["index"] for c in r["columns"]], [1, 2, 3])


class TestHighNull(unittest.TestCase):
    def test_high_null_column_flagged(self):
        r = profile_csv("a,b\n1,\n2,\n3,x\n", high_null_threshold=0.5)
        high = _anoms(r, "high_null")
        self.assertEqual([h["column"] for h in high], ["b"])
        self.assertEqual(high[0]["null_rate"], round(2 / 3, 6))

    def test_threshold_is_strict(self):
        r = profile_csv("a\n\nx\n", high_null_threshold=0.5)
        self.assertEqual(_anoms(r, "high_null"), [])

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        r = profile_csv("")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(r["column_count"], 0)
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["anomalies"], [])

    def test_blank_lines_only(self):
        r = profile_csv("\n\n\n")
        self.assertEqual(r["columns"], [])

    def test_header_only(self):
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual([c["name"] for c in r["columns"]], ["a", "b"])
        self.assertEqual(_col(r, "a")["null_rate"], 0.0)
        self.assertEqual(_col(r, "a")["type"], "string")

    def test_invalid_delimiter_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="")

    def test_custom_delimiter(self):
        r = profile_csv("a;b\n1;2\n", delimiter=";")
        self.assertEqual(r["dialect"]["delimiter"], ";")
        self.assertEqual(_col(r, "b")["type"], "int")


class TestIsoDates(unittest.TestCase):
    def test_valid_iso_dates_inferred(self):
        r = profile_csv("d\n2024-02-29\n1999-12-31\n")
        col = _col(r, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("1999-12-31", "2024-02-29"))

    def test_impossible_dates_are_strings(self):
        r = profile_csv("d\n2023-02-29\n2023-02-29\n")
        self.assertEqual(_col(r, "d")["type"], "string")

    def test_non_iso_dates_are_strings(self):
        r = profile_csv("d\n01/02/2024\n")
        self.assertEqual(_col(r, "d")["type"], "string")


class TestDeterminism(unittest.TestCase):
    def test_json_serializable_and_stable(self):
        text = "b,a,c\n1,x,2024-01-01\n2,y,bad\nq,z\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        self.assertEqual([c["name"] for c in first["columns"]], ["b", "a", "c"])
        self.assertEqual(json.loads(json.dumps(first)), first)


if __name__ == "__main__":
    unittest.main()
