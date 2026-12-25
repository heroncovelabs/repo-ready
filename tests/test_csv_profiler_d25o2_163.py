import json
import unittest

from repo_ready.csv_profiler_d25o2_163 import profile_csv, render_json


def kinds(report: dict, kind: str) -> list[dict]:
    return [a for a in report["anomalies"] if a["kind"] == kind]


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = "id,price,active,joined,name\n1,2.5,true,2024-01-31,ann\n2,3,false,2023-12-01,bob\n3,10.25,TRUE,2024-02-29,ann\n"
        report = profile_csv(text)
        columns = report["columns"]
        self.assertEqual([c["name"] for c in columns], ["id", "price", "active", "joined", "name"])
        self.assertEqual([c["index"] for c in columns], [0, 1, 2, 3, 4])
        self.assertEqual([c["type"] for c in columns], ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual((columns[0]["min"], columns[0]["max"]), (1, 3))
        self.assertEqual((columns[1]["min"], columns[1]["max"]), (2.5, 10.25))
        self.assertEqual((columns[2]["min"], columns[2]["max"]), (False, True))
        self.assertEqual((columns[3]["min"], columns[3]["max"]), ("2023-12-01", "2024-02-29"))
        self.assertEqual(columns[4]["distinct"], 2)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates_reject_invalid_calendar_days(self) -> None:
        report = profile_csv("day\n2024-02-29\n2023-02-29\n2024-03-01\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2024-02-29", "2024-03-01"))
        drift = kinds(report, "type_drift")
        self.assertEqual(
            [(a["line"], a["found"], a["value"]) for a in drift],
            [(3, "string", "2023-02-29")],
        )

    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "qty\n1\n2\nmany\n4\n2024-01-01\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual((report["columns"][0]["min"], report["columns"][0]["max"]), (1, 4))
        drift = kinds(report, "type_drift")
        self.assertEqual([(a["line"], a["found"]) for a in drift], [(4, "string"), (6, "iso_date")])
        self.assertTrue(all(a["expected"] == "int" for a in drift))

    def test_ints_widen_to_float_without_drift(self) -> None:
        report = profile_csv("x\n1\n2.5\n-3\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "float")
        self.assertEqual((column["min"], column["max"]), (-3.0, 2.5))
        self.assertEqual(kinds(report, "type_drift"), [])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = kinds(report, "ragged_row")
        self.assertEqual(
            [(a["line"], a["expected"], a["found"]) for a in ragged],
            [(3, 3, 2), (4, 3, 4)],
        )
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id, name ,id,name\n1,a,2,b\n")
        dupes = kinds(report, "duplicate_header")
        self.assertEqual(
            [(a["line"], a["column"], a["column_indexes"]) for a in dupes],
            [(1, "id", [0, 2]), (1, "name", [1, 3])],
        )

    def test_high_null_column(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n4,null\n"
        report = profile_csv(text, high_null_threshold=0.5)
        self.assertEqual(report["columns"][1]["null_rate"], 0.75)
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        high = kinds(report, "high_null_column")
        self.assertEqual(len(high), 1)
        self.assertEqual((high[0]["column"], high[0]["line"], high[0]["lines"]), ("b", 2, [2, 3, 5]))

    def test_line_numbers_account_for_blank_lines_and_multiline_cells(self) -> None:
        text = '\nid,note\n1,"two\nlines"\n\n2,x,extra\n'
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual([a["line"] for a in kinds(report, "ragged_row")], [6])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            [(c["name"], c["type"], c["null_rate"], c["min"]) for c in report["columns"]],
            [("a", "string", 0.0, None), ("b", "string", 0.0, None)],
        )
        self.assertEqual(report["anomalies"], [])

    def test_detects_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["columns"][1]["type"], "int")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv("single\nx\n")["dialect"]["delimiter"], ",")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "a,b,a\n1,x\n2,,3\nz,y,4\n"
        first = render_json(profile_csv(text))
        self.assertEqual(first, render_json(profile_csv(text)))
        self.assertEqual(json.loads(first), profile_csv(text))


if __name__ == "__main__":
    unittest.main()
