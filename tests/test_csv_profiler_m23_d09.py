import json
import unittest

from repo_ready.csv_profiler_m23_d09 import classify_cell, profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


def kinds(report: dict, kind: str) -> list:
    return [a for a in report["anomalies"] if a["kind"] == kind]


class TestClassifyCell(unittest.TestCase):
    def test_kinds(self) -> None:
        cases = {
            "": "null",
            " NA ": "null",
            "null": "null",
            "TRUE": "bool",
            "false": "bool",
            "-12": "int",
            "3.5": "float",
            "1e3": "float",
            ".5": "float",
            "inf": "string",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "2024-1-05": "string",
            "hello": "string",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(classify_cell(value), expected)


class TestTypes(unittest.TestCase):
    def test_column_types_and_bounds(self) -> None:
        text = (
            "id,price,active,when,label\n"
            "1,2.5,true,2024-03-01,b\n"
            "2,3,false,2023-12-31,a\n"
            "3,-1.25,true,2024-01-15,b\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [(c["name"], c["type"]) for c in report["columns"]],
            [
                ("id", "int"),
                ("price", "float"),
                ("active", "bool"),
                ("when", "iso_date"),
                ("label", "string"),
            ],
        )
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        self.assertEqual(column(report, "price")["min"], -1.25)
        self.assertEqual(column(report, "price")["max"], 3.0)
        self.assertEqual(column(report, "active")["min"], False)
        self.assertEqual(column(report, "label")["distinct_count"], 2)
        self.assertEqual(report["anomalies"], [])
        self.assertEqual(report["row_count"], 3)

    def test_iso_dates(self) -> None:
        report = profile_csv("d\n2024-02-29\n2021-07-04\n\n2023-01-01\n")
        col = column(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2021-07-04", "2024-02-29"))

    def test_invalid_iso_date_drifts(self) -> None:
        report = profile_csv("d\n2024-01-01\n2024-01-02\n2024-13-01\n")
        self.assertEqual(column(report, "d")["type"], "string")
        drift = kinds(report, "type_drift")
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["expected"], "iso_date")

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "age,score\n10,1\n11,2.5\nunknown,3\n12,x\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "age")["type"], "string")
        self.assertEqual(column(report, "score")["type"], "string")
        drift = kinds(report, "type_drift")
        self.assertEqual(
            [(a["line"], a["column"], a["expected"], a["actual"], a["value"]) for a in drift],
            [(4, "age", "int", "string", "unknown"), (5, "score", "float", "string", "x")],
        )

    def test_int_and_float_widen_without_drift(self) -> None:
        report = profile_csv("n\n1\n2.5\n3\n")
        self.assertEqual(column(report, "n")["type"], "float")
        self.assertEqual(kinds(report, "type_drift"), [])


class TestNulls(unittest.TestCase):
    def test_null_rate_and_high_null(self) -> None:
        report = profile_csv("a,b\n1,\n2,NULL\n3,x\n4,\n")
        col = column(report, "b")
        self.assertEqual(col["null_count"], 3)
        self.assertEqual(col["null_rate"], 0.75)
        self.assertEqual(col["distinct_count"], 1)
        high = kinds(report, "high_null")
        self.assertEqual(len(high), 1)
        self.assertEqual(high[0]["line"], 1)
        self.assertEqual(high[0]["null_lines"], [2, 3, 5])

    def test_threshold_is_configurable(self) -> None:
        text = "a\n1\nNA\n"
        self.assertEqual(kinds(profile_csv(text), "high_null"), [])
        self.assertEqual(len(kinds(profile_csv(text, null_threshold=0.4), "high_null")), 1)

    def test_all_null_column(self) -> None:
        col = column(profile_csv("a\n\nNA\n"), "a")
        self.assertEqual(col["type"], "string")
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])


class TestStructure(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = kinds(report, "ragged_row")
        self.assertEqual(
            [(a["line"], a["expected_fields"], a["actual_fields"]) for a in ragged],
            [(3, 3, 2), (4, 3, 4)],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_line_numbers_follow_multiline_records_and_blank_lines(self) -> None:
        text = '\nname,n\n"multi\nline",1\n\nshort\n'
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 2)
        ragged = kinds(report, "ragged_row")
        self.assertEqual([a["line"] for a in ragged], [6])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,id\n1,a,2,b,3\n")
        dupes = kinds(report, "duplicate_header")
        self.assertEqual(
            [(a["line"], a["column"], a["column_indexes"]) for a in dupes],
            [(1, "id", [0, 2, 4]), (1, "name", [1, 3])],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertIsNone(report["header_line"])
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"], [])


class TestDialectAndDeterminism(unittest.TestCase):
    def test_sniffs_delimiter(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["delimiter"], ",")

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_report_is_json_serializable_and_stable(self) -> None:
        text = "x,x,y\n1,2\n2024-01-01,b,\n,,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        lines = [a["line"] for a in json.loads(first)["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
