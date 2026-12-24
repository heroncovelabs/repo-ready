import json
import unittest

from repo_ready.csv_profiler_d24a6_069 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


def _anomalies(report, kind):
    return [a for a in report["anomalies"] if a["type"] == kind]


class TestMixedTypes(unittest.TestCase):
    def test_types_nulls_distinct_and_bounds(self):
        text = "i,f,b,d,s\n1,1.5,true,2024-01-02,apple\n-3,2,False,2023-12-31,\n,3e2,TRUE,2024-01-02,banana\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        i = _col(report, "i")
        self.assertEqual((i["type"], i["null_count"], i["min"], i["max"]), ("int", 1, -3, 1))
        f = _col(report, "f")
        self.assertEqual((f["type"], f["min"], f["max"]), ("float", 1.5, 300.0))
        b = _col(report, "b")
        self.assertEqual((b["type"], b["min"], b["max"], b["distinct_count"]), ("bool", False, True, 3))
        d = _col(report, "d")
        self.assertEqual((d["type"], d["min"], d["max"], d["distinct_count"]), ("iso_date", "2023-12-31", "2024-01-02", 2))
        s = _col(report, "s")
        self.assertEqual((s["type"], s["null_count"], s["null_rate"], s["distinct_count"]), ("string", 1, round(1 / 3, 6), 2))
        self.assertEqual(s["min"], "apple")
        self.assertEqual(s["max"], "banana")

    def test_int_and_float_mix_is_float(self):
        report = profile_csv("x\n1\n2.5\n")
        self.assertEqual(_col(report, "x")["type"], "float")
        self.assertEqual(_anomalies(report, "type_drift"), [])

    def test_mixed_text_is_string(self):
        report = profile_csv("x\n1\nabc\n")
        self.assertEqual(_col(report, "x")["type"], "string")

    def test_nan_and_inf_are_strings(self):
        report = profile_csv("x\nnan\ninf\n")
        self.assertEqual(_col(report, "x")["type"], "string")

    def test_invalid_date_is_string(self):
        report = profile_csv("d\n2024-02-30\n")
        self.assertEqual(_col(report, "d")["type"], "string")

    def test_iso_date_only_strict_format(self):
        report = profile_csv("d\n2024-01-05\n2024-1-5\n")
        self.assertEqual(_col(report, "d")["type"], "string")
        drift = _anomalies(report, "type_drift")
        self.assertEqual([(a["line"], a["expected"], a["actual"]) for a in drift], [(3, "iso_date", "string")])


class TestRaggedAndDrift(unittest.TestCase):
    def test_ragged_rows_have_exact_lines(self):
        text = "a,b\n1,2\n3\n4,5,6\n"
        report = profile_csv(text)
        ragged = _anomalies(report, "ragged_row")
        self.assertEqual(
            ragged,
            [
                {"type": "ragged_row", "line": 3, "expected": 2, "actual": 1},
                {"type": "ragged_row", "line": 4, "expected": 2, "actual": 3},
            ],
        )
        self.assertEqual(_col(report, "b")["null_count"], 1)

    def test_blank_lines_are_skipped_but_counted(self):
        text = "a\n\n1\n\n2\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(_anomalies(report, "ragged_row"), [])

    def test_quoted_multiline_record_line_number(self):
        text = 'a,b\n"x\ny",1\n3,oops\n'
        report = profile_csv(text)
        self.assertEqual(_anomalies(report, "ragged_row"), [])
        drift = [a for a in _anomalies(report, "type_drift") if a["column"] == "b"]
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)

    def test_type_drift_reports_exact_line(self):
        text = "n\n1\n2\nx\n4\n"
        report = profile_csv(text)
        drift = _anomalies(report, "type_drift")
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["expected"], "int")
        self.assertEqual(drift[0]["actual"], "string")
        self.assertEqual(drift[0]["value"], "x")

    def test_int_cells_in_float_column_are_not_drift(self):
        report = profile_csv("n\n1.5\n2\n3\n")
        self.assertEqual(_anomalies(report, "type_drift"), [])


class TestDuplicateAndNulls(unittest.TestCase):
    def test_duplicate_headers(self):
        report = profile_csv("a,b,a\n1,2,3\n")
        self.assertEqual(
            _anomalies(report, "duplicate_header"),
            [{"type": "duplicate_header", "line": 1, "name": "a", "indices": [0, 2]}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b", "a"])

    def test_high_null_column(self):
        report = profile_csv("a,b\n,1\n,2\nx,3\n", high_null_threshold=0.5)
        flagged = _anomalies(report, "high_null_column")
        self.assertEqual(len(flagged), 1)
        self.assertEqual(flagged[0]["column"], "a")
        self.assertEqual(flagged[0]["line"], 1)
        self.assertEqual(flagged[0]["null_rate"], round(2 / 3, 6))

    def test_threshold_is_strict(self):
        report = profile_csv("a\n\nx\n", high_null_threshold=0.5)
        self.assertEqual(_anomalies(report, "high_null_column"), [])

    def test_short_row_missing_cells_count_as_nulls(self):
        report = profile_csv("a,b\n1\n2,3\n")
        self.assertEqual(_col(report, "b")["null_count"], 1)


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["anomalies"], [])

    def test_only_blank_lines(self):
        report = profile_csv("\n\n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        col = _col(report, "a")
        self.assertEqual((col["type"], col["null_rate"], col["min"], col["max"]), ("string", 0.0, None, None))
        self.assertEqual(report["anomalies"], [])

    def test_all_null_column(self):
        report = profile_csv("a\n\n")
        col = _col(report, "a")
        self.assertEqual((col["null_count"], col["distinct_count"], col["min"]), (0, 0, None))


class TestDeterminismAndDialect(unittest.TestCase):
    def test_report_is_json_serializable_and_stable(self):
        text = "b,a\n2,x\n1,y\n"
        first = profile_csv(text)
        self.assertEqual(json.dumps(first), json.dumps(profile_csv(text)))
        self.assertEqual([c["name"] for c in first["columns"]], ["b", "a"])
        self.assertEqual([c["index"] for c in first["columns"]], [0, 1])

    def test_explicit_delimiter(self):
        report = profile_csv("a;b\n1;2\n", delimiter=";")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(_col(report, "b")["max"], 2)

    def test_sniffed_semicolon(self):
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")

    def test_default_delimiter_is_comma(self):
        report = profile_csv("a,b\n1,2\n")
        self.assertEqual(report["dialect"], {"delimiter": ",", "quotechar": '"'})

    def test_invalid_arguments(self):
        with self.assertRaises(TypeError):
            profile_csv(None)
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="")
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="::")
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=True)


if __name__ == "__main__":
    unittest.main()
