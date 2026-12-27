import json
import unittest

from repo_ready.csv_profiler_d27o10c_053 import classify_value, profile_csv


def _kinds(report):
    return [(a["kind"], a["line"]) for a in report["anomalies"]]


class TestClassifyValue(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-3.5e2"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("hello"), "string")
        self.assertIsNone(classify_value("  "))
        self.assertIsNone(classify_value("N/A"))


class TestProfileCsv(unittest.TestCase):
    def test_infers_types_nulls_distinct_and_bounds(self) -> None:
        text = (
            "id,score,active,joined,name\n"
            "1,2.5,true,2024-01-05,ann\n"
            "2,3,false,2023-12-31,bob\n"
            "3,,true,2024-03-01,ann\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])
        cols = {c["name"]: c for c in report["columns"]}
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "score", "active", "joined", "name"])
        self.assertEqual(cols["id"]["type"], "int")
        self.assertEqual((cols["id"]["min"], cols["id"]["max"]), (1, 3))
        self.assertEqual(cols["score"]["type"], "float")
        self.assertEqual((cols["score"]["min"], cols["score"]["max"]), (2.5, 3.0))
        self.assertEqual(cols["score"]["null_count"], 1)
        self.assertEqual(cols["score"]["null_rate"], 0.3333)
        self.assertEqual(cols["active"]["type"], "bool")
        self.assertEqual((cols["active"]["min"], cols["active"]["max"]), (False, True))
        self.assertEqual(cols["name"]["distinct_count"], 2)
        self.assertEqual((cols["name"]["min"], cols["name"]["max"]), ("ann", "bob"))

    def test_iso_dates(self) -> None:
        report = profile_csv("d\n2024-02-29\n2021-07-04\n2030-01-01\n")
        col = report["columns"][0]
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2021-07-04", "2030-01-01"))

    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "qty\n1\n2\nabc\n4\n2024-01-01\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual((report["columns"][0]["min"], report["columns"][0]["max"]), (1, 4))
        drift = [a for a in report["anomalies"] if a["kind"] == "type_drift"]
        self.assertEqual(
            [(a["line"], a["actual"], a["value"]) for a in drift],
            [(4, "string", "abc"), (6, "iso_date", "2024-01-01")],
        )

    def test_ragged_rows_with_multiline_field(self) -> None:
        text = 'a,b,c\n1,"two\nlines",3\n4,5\n\n6,7,8,9\n'
        report = profile_csv(text)
        ragged = [a for a in report["anomalies"] if a["kind"] == "ragged_row"]
        self.assertEqual([(a["line"], a["actual_fields"]) for a in ragged], [(4, 2), (6, 4)])
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nx,y,x\n1,2,3\n")
        self.assertEqual(report["dialect"]["header_line"], 2)
        dup = report["anomalies"][0]
        self.assertEqual(dup["kind"], "duplicate_header")
        self.assertEqual((dup["line"], dup["column"], dup["first_column"]), (2, 2, 0))
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_high_null_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,null\n3,x\n", high_null_threshold=0.6)
        high = [a for a in report["anomalies"] if a["kind"] == "high_null"]
        self.assertEqual(len(high), 1)
        self.assertEqual((high[0]["name"], high[0]["line"], high[0]["null_lines"]), ("b", 1, [2, 3]))

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n  \n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
        header_only = profile_csv("a,b\n")
        self.assertEqual([c["type"] for c in header_only["columns"]], ["string", "string"])
        self.assertEqual(header_only["anomalies"], [])

    def test_detects_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2,5\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["columns"][1]["type"], "string")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,when,v\n1,2024-01-01,x\n2,2024-02-02,\n3,oops\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(_kinds(profile_csv(text)), [("high_null", 1), ("ragged_row", 4), ("type_drift", 4)])


if __name__ == "__main__":
    unittest.main()
