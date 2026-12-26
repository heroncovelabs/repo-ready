import json
import unittest

from repo_ready.csv_profiler_d25o6a_178 import profile_csv


def kinds(report: dict) -> list[tuple[str, object]]:
    return [(a["kind"], a["line"]) for a in report["anomalies"]]


class TestProfileColumns(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,2.5,true,2024-01-02,alpha\n"
            "2,3,false,2024-03-04,beta\n"
            "3,,yes,2023-12-31,alpha\n"
        )
        report = profile_csv(text)
        cols = {c["name"]: c for c in report["columns"]}
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "joined", "name"])
        self.assertEqual(cols["id"]["type"], "int")
        self.assertEqual((cols["id"]["min"], cols["id"]["max"]), (1, 3))
        self.assertEqual(cols["price"]["type"], "float")
        self.assertEqual((cols["price"]["min"], cols["price"]["max"]), (2.5, 3.0))
        self.assertEqual(cols["price"]["null_count"], 1)
        self.assertEqual(cols["price"]["null_rate"], round(1 / 3, 6))
        self.assertEqual(cols["active"]["type"], "bool")
        self.assertEqual(cols["joined"]["type"], "iso_date")
        self.assertEqual((cols["joined"]["min"], cols["joined"]["max"]), ("2023-12-31", "2024-03-04"))
        self.assertEqual(cols["name"]["type"], "string")
        self.assertEqual(cols["name"]["distinct_count"], 2)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual(report["anomalies"], [])

    def test_string_bounds_and_distinct(self) -> None:
        report = profile_csv("c\nb\na\nb\n")
        (col,) = report["columns"]
        self.assertEqual(col["type"], "string")
        self.assertEqual((col["min"], col["max"]), ("a", "b"))
        self.assertEqual(col["distinct_count"], 2)

    def test_all_null_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        cols = {c["name"]: c for c in report["columns"]}
        self.assertEqual(cols["b"]["type"], "string")
        self.assertEqual(cols["b"]["null_count"], 2)
        self.assertEqual(cols["b"]["null_rate"], 1.0)
        self.assertIsNone(cols["b"]["min"])
        self.assertIsNone(cols["b"]["max"])
        self.assertEqual(cols["b"]["distinct_count"], 0)

    def test_int_and_float_mix_is_float(self) -> None:
        (col,) = profile_csv("x\n1\n2.5\n")["columns"]
        self.assertEqual(col["type"], "float")

    def test_iso_date_rejects_impossible_day(self) -> None:
        (col,) = profile_csv("d\n2024-02-29\n2023-02-30\n")["columns"]
        self.assertEqual(col["type"], "string")

    def test_dates_with_drift_is_one_drift_anomaly(self) -> None:
        report = profile_csv("d\n2024-01-01\n2024-01-02\nnot-a-date\n")
        self.assertEqual(report["columns"][0]["type"], "iso_date")
        self.assertEqual(kinds(report), [("type_drift", 4)])
        self.assertEqual(report["columns"][0]["max"], "2024-01-02")


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_report_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n10,11,12\n"
        report = profile_csv(text)
        self.assertEqual(kinds(report), [("ragged_row", 3), ("ragged_row", 4)])
        self.assertEqual(report["anomalies"][0]["detail"], "expected 3 fields, found 2")
        self.assertEqual(report["row_count"], 2)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(kinds(report), [("duplicate_header", 1)])
        self.assertEqual(report["anomalies"][0]["column"], "id")
        self.assertEqual(report["anomalies"][0]["detail"], "header name 'id' appears 2 times")

    def test_high_null_column_threshold(self) -> None:
        text = "a,b\n1,\n2,\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(kinds(report), [("high_null_column", None)])
        self.assertEqual(report["anomalies"][0]["column"], "b")
        self.assertEqual(profile_csv(text, high_null_rate=0.7)["anomalies"], [])

    def test_type_drift_exact_line(self) -> None:
        text = "n\n1\n2\nx\n4\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual(kinds(report), [("type_drift", 4)])
        self.assertEqual((report["columns"][0]["min"], report["columns"][0]["max"]), (1, 4))

    def test_drift_line_is_exact_after_null_cell(self) -> None:
        text = "n,m\n,1\n2,2\n3,3\nx,4\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][0]["null_count"], 1)
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual(kinds(report), [("type_drift", 5)])

    def test_quoted_multiline_field_keeps_start_line(self) -> None:
        text = 'a,b\n"x\ny",1\n2,zz\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(kinds(report), [])


class TestDialectAndEmpty(unittest.TestCase):
    def test_semicolon_dialect(self) -> None:
        report = profile_csv("a;b\n1;2\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["dialect"]["line_terminator"], "LF")
        self.assertEqual(report["columns"][1]["type"], "int")

    def test_crlf_terminator(self) -> None:
        self.assertEqual(profile_csv("a,b\r\n1,2\r\n")["dialect"]["line_terminator"], "CRLF")

    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 2)
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)

    def test_blank_lines_skipped(self) -> None:
        report = profile_csv("a\n\n1\n")
        self.assertEqual(report["row_count"], 1)
        self.assertEqual(report["columns"][0]["type"], "int")

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "a,b\n1,x\n2,\n3\n"
        first = profile_csv(text)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(profile_csv(text), sort_keys=True))

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n")  # type: ignore[arg-type]
        for bad in (-0.1, 1.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv("a\n1\n", high_null_rate=bad)
        with self.assertRaises(TypeError):
            profile_csv("a\n1\n", high_null_rate=True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
