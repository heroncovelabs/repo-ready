import json
import unittest

from repo_ready.csv_profiler_d27o9b_115 import (
    classify_value,
    detect_delimiter,
    profile_csv,
)


def _column(report, name):
    return next(column for column in report["columns"] if column["name"] == name)


def _kinds(report):
    return [(a["kind"], a["line"], a["column"]) for a in report["anomalies"]]


class ClassifyValueTest(unittest.TestCase):
    def test_classifies_each_type(self) -> None:
        self.assertEqual(classify_value("-12"), ("int", -12))
        self.assertEqual(classify_value("3.5e2"), ("float", 350.0))
        self.assertEqual(classify_value("Yes"), ("bool", True))
        self.assertEqual(classify_value("2024-02-29")[0], "iso_date")
        self.assertEqual(classify_value("2023-02-29"), ("string", "2023-02-29"))
        self.assertEqual(classify_value("1e999"), ("string", "1e999"))
        self.assertEqual(classify_value("abc"), ("string", "abc"))


class ProfileCsvTest(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = (
            "id,score,active,label\n"
            "1,2.5,true,b\n"
            "2,3,false,a\n"
            "3,-1.25,yes,c\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [(c["name"], c["type"]) for c in report["columns"]],
            [("id", "int"), ("score", "float"), ("active", "bool"), ("label", "string")],
        )
        score = _column(report, "score")
        self.assertEqual((score["min"], score["max"]), (-1.25, 3.0))
        self.assertEqual(score["type_counts"]["int"], 1)
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        self.assertEqual(_column(report, "active")["min"], False)
        self.assertEqual(_column(report, "label")["max"], "c")
        self.assertEqual(_column(report, "label")["distinct_count"], 3)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])

    def test_type_drift_reports_exact_lines(self) -> None:
        text = "id,qty\n1,10\n2,ten\n\n3,30\nx,40\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "qty")["type"], "int")
        self.assertEqual(_column(report, "qty")["min"], 10)
        self.assertEqual(_column(report, "id")["max"], 3)
        drift = report["anomalies"]
        self.assertEqual(_kinds(report), [("type_drift", 3, 2), ("type_drift", 6, 1)])
        self.assertEqual(drift[0]["value"], "ten")
        self.assertEqual(drift[0]["expected_type"], "int")
        self.assertEqual(drift[0]["actual_type"], "string")

    def test_ragged_rows_and_missing_cells_are_null(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(_kinds(report), [("ragged_row", 3, None), ("ragged_row", 4, None)])
        self.assertEqual(report["anomalies"][0]["actual_fields"], 2)
        self.assertEqual(report["anomalies"][1]["actual_fields"], 4)
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_multiline_record_reports_start_line(self) -> None:
        text = 'name,n\n"multi\nline",1\nshort\n'
        report = profile_csv(text)
        self.assertEqual(_kinds(report), [("ragged_row", 4, None)])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,id\n1,a,2,b,3\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            _kinds(report),
            [
                ("duplicate_header", 2, 3),
                ("duplicate_header", 2, 4),
                ("duplicate_header", 2, 5),
            ],
        )
        self.assertEqual(report["anomalies"][2]["first_column"], 1)
        self.assertEqual(len(report["columns"]), 5)

    def test_high_null_column(self) -> None:
        text = "a,b\n1,\n2,NA\n3,null\n4,x\n"
        report = profile_csv(text)
        b = _column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(_kinds(report), [("high_null_column", 1, 2)])
        self.assertEqual(profile_csv(text, high_null_threshold=0.8)["anomalies"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n2024-01-15\n2024-13-01\n"
        report = profile_csv(text)
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(_kinds(report), [("type_drift", 5, 1)])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["row_count"], 0)

    def test_header_only_and_all_null_column(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(_column(report, "a")["null_rate"], 0.0)
        self.assertIsNone(_column(report, "a")["min"])
        all_null = _column(profile_csv("a,b\n1,\n2,\n"), "b")
        self.assertEqual((all_null["type"], all_null["min"]), ("string", None))

    def test_delimiter_detection(self) -> None:
        self.assertEqual(detect_delimiter("a;b;c\n1;2;3\n"), ";")
        self.assertEqual(detect_delimiter("a\tb\n"), "\t")
        self.assertEqual(detect_delimiter("single\n"), ",")
        report = profile_csv("a|b\n1|2\n")
        self.assertEqual(report["dialect"]["delimiter"], "|")
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "x,y,x\n1,2024-01-01,a\n2.5,,b,extra\nfoo,2024-02-01\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        self.assertEqual(
            [c["position"] for c in json.loads(first)["columns"]], [1, 2, 3]
        )


if __name__ == "__main__":
    unittest.main()
