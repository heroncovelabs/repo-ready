import json
import unittest

from repo_ready.csv_profiler_d24a6_109 import (
    classify_value,
    detect_delimiter,
    profile_csv,
)


def _kinds(report, kind):
    return [anomaly for anomaly in report["anomalies"] if anomaly["kind"] == kind]


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-7"), "int")
        self.assertEqual(classify_value("3.5"), "float")
        self.assertEqual(classify_value("1e3"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("hello"), "string")

    def test_nulls(self) -> None:
        for value in ("", "  ", "NA", "n/a", "Null", "none"):
            self.assertIsNone(classify_value(value))

    def test_invalid_dates_and_non_finite_floats_are_strings(self) -> None:
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("2024-13-01"), "string")
        self.assertEqual(classify_value("1e999"), "string")


class TestDetectDelimiter(unittest.TestCase):
    def test_detects_candidates(self) -> None:
        self.assertEqual(detect_delimiter("a;b;c\n1;2;3\n"), ";")
        self.assertEqual(detect_delimiter("a\tb\n1\t2\n"), "\t")
        self.assertEqual(detect_delimiter("single\n1\n"), ",")
        self.assertEqual(detect_delimiter(""), ",")


class TestProfileCsv(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertIsNone(report["columns"][0]["min"])
        self.assertEqual(report["anomalies"], [])

    def test_mixed_types_and_bounds(self) -> None:
        text = (
            "id,price,active,name\n"
            "3,1.5,true,bob\n"
            "1,2,false,alice\n"
            "2,10.25,TRUE,carol\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        columns = {c["name"]: c for c in report["columns"]}
        self.assertEqual(columns["id"]["type"], "int")
        self.assertEqual((columns["id"]["min"], columns["id"]["max"]), (1, 3))
        self.assertEqual(columns["price"]["type"], "float")
        self.assertEqual((columns["price"]["min"], columns["price"]["max"]), (1.5, 10.25))
        self.assertEqual(columns["active"]["type"], "bool")
        self.assertEqual((columns["active"]["min"], columns["active"]["max"]), (False, True))
        self.assertEqual(columns["name"]["type"], "string")
        self.assertEqual((columns["name"]["min"], columns["name"]["max"]), ("alice", "carol"))
        self.assertEqual(columns["id"]["distinct_count"], 3)
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n2024-01-15\n2024-03-01\n"
        column = profile_csv(text)["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual(column["min"], "2023-12-31")
        self.assertEqual(column["max"], "2024-03-01")
        self.assertEqual(column["distinct_count"], 3)

    def test_type_drift_lines(self) -> None:
        text = "n,d\n1,2024-01-01\noops,2024-01-02\n3,soon\n4,2024-01-04\n"
        report = profile_csv(text)
        drift = _kinds(report, "type_drift")
        self.assertEqual(
            [(a["line"], a["column"], a["expected"], a["found"], a["value"]) for a in drift],
            [(3, "n", "int", "string", "oops"), (4, "d", "iso_date", "string", "soon")],
        )
        self.assertEqual(report["columns"][0]["min"], 1)
        self.assertEqual(report["columns"][0]["max"], 4)

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = _kinds(report, "ragged_row")
        self.assertEqual(
            [(a["line"], a["expected"], a["found"]) for a in ragged],
            [(3, 3, 2), (5, 3, 4)],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id\n1,a,2\n")
        duplicates = _kinds(report, "duplicate_header")
        self.assertEqual(duplicates, [
            {"kind": "duplicate_header", "line": 2, "column": "id", "indices": [0, 2]}
        ])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n"
        report = profile_csv(text)
        high = _kinds(report, "high_null")
        self.assertEqual(len(high), 1)
        self.assertEqual((high[0]["line"], high[0]["column"]), (1, "b"))
        self.assertEqual(high[0]["lines"], [2, 3])
        self.assertEqual(report["columns"][1]["null_rate"], round(2 / 3, 6))
        self.assertEqual(_kinds(profile_csv(text, high_null_threshold=0.7), "high_null"), [])

    def test_multiline_quoted_cells_keep_line_numbers(self) -> None:
        text = 'a,b\n"multi\nline",1\nx,oops\n'
        report = profile_csv(text)
        drift = _kinds(report, "type_drift")
        self.assertEqual([(a["line"], a["value"]) for a in drift], [(4, "oops")])

    def test_semicolon_dialect(self) -> None:
        report = profile_csv("a;b\n1;2\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])

    def test_deterministic_json_and_order(self) -> None:
        text = "z,a,m\n1,x,2024-01-01\n2,,bad\n3,y\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        report = json.loads(first)
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])
        lines = [a["line"] for a in report["anomalies"]]
        self.assertEqual(lines, sorted(lines))

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
