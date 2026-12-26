import json
import unittest

from repo_ready.csv_profiler_d26o8b_027 import (
    classify_value,
    detect_delimiter,
    is_null,
    profile_csv,
)


def _kinds(report):
    return [anomaly["kind"] for anomaly in report["anomalies"]]


class TestClassifyValue(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-7"), "int")
        self.assertEqual(classify_value("3.14"), "float")
        self.assertEqual(classify_value("1e5"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("no"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("hello"), "string")

    def test_invalid_iso_date_is_string(self) -> None:
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("2024-13-01"), "string")

    def test_null_tokens(self) -> None:
        for value in ("", "  ", "NA", "n/a", "null", "None"):
            self.assertTrue(is_null(value), value)
        self.assertFalse(is_null("0"))


class TestDetectDelimiter(unittest.TestCase):
    def test_detects_common_delimiters(self) -> None:
        self.assertEqual(detect_delimiter("a,b,c\n1,2,3\n"), ",")
        self.assertEqual(detect_delimiter("a;b;c\n1;2;3\n"), ";")
        self.assertEqual(detect_delimiter("a\tb\n1\t2\n"), "\t")
        self.assertEqual(detect_delimiter("a|b\n"), "|")

    def test_defaults_to_comma(self) -> None:
        self.assertEqual(detect_delimiter(""), ",")
        self.assertEqual(detect_delimiter("single\n"), ",")

    def test_semicolon_profile(self) -> None:
        report = profile_csv("a;b\n1;x\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "string"])


class TestProfileColumns(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = (
            "id,price,active,joined,note\n"
            "1,9.5,true,2024-01-05,alpha\n"
            "2,10,false,2023-12-31,beta\n"
            "3,,yes,2024-03-01,alpha\n"
        )
        report = profile_csv(text)
        columns = report["columns"]
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [c["name"] for c in columns], ["id", "price", "active", "joined", "note"]
        )
        self.assertEqual(
            [c["type"] for c in columns], ["int", "float", "bool", "iso_date", "string"]
        )
        self.assertEqual((columns[0]["min"], columns[0]["max"]), (1, 3))
        self.assertEqual((columns[1]["min"], columns[1]["max"]), (9.5, 10.0))
        self.assertEqual(columns[1]["null_count"], 1)
        self.assertEqual(columns[1]["null_rate"], 0.333333)
        self.assertEqual(columns[1]["type_counts"], {"int": 1, "float": 1})
        self.assertEqual((columns[2]["min"], columns[2]["max"]), (False, True))
        self.assertEqual(columns[4]["distinct_count"], 2)
        self.assertEqual((columns[4]["min"], columns[4]["max"]), ("alpha", "beta"))
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-02-29\n2023-01-01\n2025-12-31\n2023-01-01\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual(column["min"], "2023-01-01")
        self.assertEqual(column["max"], "2025-12-31")
        self.assertEqual(column["distinct_count"], 3)

    def test_all_null_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,NA\n")
        column = report["columns"][1]
        self.assertEqual(column["type"], "string")
        self.assertEqual(column["null_rate"], 1.0)
        self.assertIsNone(column["min"])
        self.assertIsNone(column["max"])


class TestAnomalies(unittest.TestCase):
    def test_type_drift_line_numbers(self) -> None:
        text = "id,when\n1,2024-01-01\n2,soon\n\nthree,2024-01-03\n4,2024-01-04\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"],
            [
                {
                    "kind": "type_drift",
                    "line": 3,
                    "column": "when",
                    "position": 2,
                    "expected_type": "iso_date",
                    "actual_type": "string",
                    "value": "soon",
                },
                {
                    "kind": "type_drift",
                    "line": 5,
                    "column": "id",
                    "position": 1,
                    "expected_type": "int",
                    "actual_type": "string",
                    "value": "three",
                },
            ],
        )

    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            report["anomalies"],
            [
                {"kind": "ragged_row", "line": 3, "expected_fields": 3, "actual_fields": 2},
                {"kind": "ragged_row", "line": 4, "expected_fields": 3, "actual_fields": 4},
            ],
        )
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_multiline_record_reports_start_line(self) -> None:
        report = profile_csv('a,b\n1,"x\ny"\n2\n')
        self.assertEqual(report["anomalies"][0]["kind"], "ragged_row")
        self.assertEqual(report["anomalies"][0]["line"], 4)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            report["anomalies"],
            [
                {"kind": "duplicate_header", "line": 1, "column": "id", "positions": [1, 3]},
                {"kind": "duplicate_header", "line": 1, "column": "name", "positions": [2, 4]},
            ],
        )
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_header_after_blank_lines(self) -> None:
        report = profile_csv("\n\na,a\n1,2\n")
        self.assertEqual(report["header_line"], 3)
        self.assertEqual(report["anomalies"][0]["line"], 3)

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(
            report["anomalies"],
            [{"kind": "high_null", "line": 1, "column": "b", "position": 2, "null_rate": 0.666667}],
        )
        strict = profile_csv("a,b\n1,\n2,\n3,x\n", null_threshold=0.9)
        self.assertEqual(strict["anomalies"], [])

    def test_anomaly_order(self) -> None:
        report = profile_csv("a,a\n1\nx,\n")
        self.assertEqual(
            _kinds(report), ["duplicate_header", "ragged_row", "type_drift", "high_null"]
        )


class TestEmptyAndDeterminism(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n", "  \n"):
            report = profile_csv(text)
            self.assertEqual(report["header"], [])
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"], [])

    def test_json_serializable_and_deterministic(self) -> None:
        text = "id,id,when,flag\n1,a,2024-01-01,true\n2,b\nx,c,2024-01-02,no\n"
        first = json.dumps(profile_csv(text))
        second = json.dumps(profile_csv(text))
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first), profile_csv(text))


if __name__ == "__main__":
    unittest.main()
