import json
import unittest

from repo_ready.csv_profiler_d24e1_221 import profile_csv


def _column(report, name):
    return next(column for column in report["columns"] if column["name"] == name)


def _anomalies(report, kind):
    return [item for item in report["anomalies"] if item["kind"] == kind]


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "3,1.5,true,2024-02-29,carol\n"
            "1,2,False,2023-12-31,alice\n"
            "2,-0.25,TRUE,2024-01-15,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [column["type"] for column in report["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        self.assertEqual((_column(report, "price")["min"], _column(report, "price")["max"]), (-0.25, 2))
        self.assertEqual((_column(report, "active")["min"], _column(report, "active")["max"]), (False, True))
        self.assertEqual(
            (_column(report, "joined")["min"], _column(report, "joined")["max"]),
            ("2023-12-31", "2024-02-29"),
        )
        self.assertEqual((_column(report, "name")["min"], _column(report, "name")["max"]), ("alice", "carol"))
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates_must_be_real_calendar_dates(self) -> None:
        report = profile_csv("day\n2024-01-01\n2024-01-02\n2023-02-30\n")
        column = _column(report, "day")
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2024-01-01", "2024-01-02"))
        drift = _anomalies(report, "type_drift")
        self.assertEqual(len(drift), 1)
        self.assertEqual((drift[0]["line"], drift[0]["actual"], drift[0]["value"]), (4, "string", "2023-02-30"))

    def test_null_rates_and_distinct_counts(self) -> None:
        report = profile_csv("a,b\n1,x\n,x\nNULL,y\nn/a,x\n", null_threshold=0.9)
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"], a["distinct_count"]), (3, 0.75, 1))
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (0, 0.0, 2))
        self.assertEqual(report["anomalies"], [])


class TestMixedTypes(unittest.TestCase):
    def test_type_drift_reports_exact_lines(self) -> None:
        text = "qty,flag\n1,true\n2,false\nlots,true\n4,7\n5,false\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "qty")["type"], "int")
        self.assertEqual((_column(report, "qty")["min"], _column(report, "qty")["max"]), (1, 5))
        self.assertEqual(
            [(item["line"], item["column"], item["expected"], item["actual"]) for item in _anomalies(report, "type_drift")],
            [(4, "qty", "int", "string"), (5, "flag", "bool", "int")],
        )

    def test_int_and_float_widen_to_float(self) -> None:
        report = profile_csv("v\n1\n2.5\n3\n")
        self.assertEqual(_column(report, "v")["type"], "float")
        self.assertEqual(_anomalies(report, "type_drift"), [])

    def test_tie_resolves_to_string(self) -> None:
        report = profile_csv("v\n1\nabc\n")
        self.assertEqual(_column(report, "v")["type"], "string")
        self.assertEqual([item["line"] for item in _anomalies(report, "type_drift")], [2])

    def test_multiline_record_reported_at_first_line(self) -> None:
        text = 'n,note\n1,a\nx,"one\ntwo"\n3\n'
        report = profile_csv(text)
        self.assertEqual([(item["line"], item["column"]) for item in _anomalies(report, "type_drift")], [(3, "n")])
        self.assertEqual([item["line"] for item in _anomalies(report, "ragged_row")], [5])


class TestStructuralAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            _anomalies(report, "ragged_row"),
            [
                {"kind": "ragged_row", "line": 3, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            _anomalies(report, "duplicate_header"),
            [
                {"kind": "duplicate_header", "line": 1, "name": "id", "columns": [0, 2]},
                {"kind": "duplicate_header", "line": 1, "name": "name", "columns": [1, 3]},
            ],
        )
        self.assertEqual([column["index"] for column in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(
            _anomalies(report, "high_null"),
            [{"kind": "high_null", "column": "b", "index": 1, "null_rate": 0.666667}],
        )

    def test_blank_lines_keep_physical_line_numbers(self) -> None:
        report = profile_csv("\na,b\n1,2\n\n3\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual([item["line"] for item in _anomalies(report, "ragged_row")], [5])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            report["columns"][0],
            {
                "index": 0,
                "name": "a",
                "type": "string",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 0,
                "min": None,
                "max": None,
            },
        )
        self.assertEqual(report["anomalies"], [])


class TestDialectAndDeterminism(unittest.TestCase):
    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([column["type"] for column in report["columns"]], ["int", "int"])

    def test_explicit_delimiter_overrides_sniffing(self) -> None:
        report = profile_csv("a|b\n1|2\n", delimiter=",")
        self.assertEqual([column["name"] for column in report["columns"]], ["a|b"])

    def test_report_is_json_serializable_and_stable(self) -> None:
        text = "id,id,v\n1,2,x\n,3\n4,5,2024-01-01\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        self.assertEqual(
            [item["kind"] for item in json.loads(first)["anomalies"]],
            ["duplicate_header", "ragged_row", "type_drift"],
        )

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a\n1\n")
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter=",,")
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
