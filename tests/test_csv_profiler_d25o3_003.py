import json
import unittest

from repo_ready.csv_profiler_d25o3_003 import (
    classify_value,
    profile_csv,
    sniff_delimiter,
)


def column(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


def kinds(report, kind):
    return [a for a in report["anomalies"] if a["kind"] == kind]


class TestClassifyValue(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-7"), "int")
        self.assertEqual(classify_value("3.5"), "float")
        self.assertEqual(classify_value("1e3"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("hello"), "string")

    def test_invalid_calendar_date_is_string(self) -> None:
        self.assertEqual(classify_value("2023-02-30"), "string")


class TestTypeInference(unittest.TestCase):
    def test_mixed_types_per_column(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,9.5,true,2024-01-05,alice\n"
            "2,10,false,2023-12-31,bob\n"
            "3,,TRUE,2024-03-01,carol\n"
        )
        report = profile_csv(text)
        types = [(c["name"], c["type"]) for c in report["columns"]]
        self.assertEqual(
            types,
            [
                ("id", "int"),
                ("price", "float"),
                ("active", "bool"),
                ("joined", "iso_date"),
                ("name", "string"),
            ],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(column(report, "id")["min"], 1)
        self.assertEqual(column(report, "id")["max"], 3)
        self.assertEqual(column(report, "price")["min"], 9.5)
        self.assertEqual(column(report, "price")["max"], 10.0)
        self.assertEqual(column(report, "price")["null_count"], 1)
        self.assertEqual(column(report, "price")["null_rate"], 0.333333)
        self.assertEqual(column(report, "active")["min"], False)
        self.assertEqual(column(report, "active")["max"], True)
        self.assertEqual(column(report, "name")["min"], "alice")
        self.assertEqual(column(report, "name")["max"], "carol")
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates_bounds(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n2024-01-15\n2024-01-15\n"
        col = profile_csv(text)["columns"][0]
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual(col["min"], "2023-12-31")
        self.assertEqual(col["max"], "2024-03-01")
        self.assertEqual(col["distinct_count"], 3)

    def test_distinct_counts_ignore_nulls(self) -> None:
        text = "v\na\nb\na\nNULL\n\n"
        col = profile_csv(text)["columns"][0]
        self.assertEqual(col["distinct_count"], 2)
        self.assertEqual(col["null_count"], 1)


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_with_line_numbers(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            kinds(report, "ragged_row"),
            [
                {"kind": "ragged_row", "line": 3, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_line_numbers_account_for_multiline_quotes_and_blanks(self) -> None:
        text = 'a,b\n"x\ny",1\n\n2\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(kinds(report, "ragged_row")[0]["line"], 5)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            kinds(report, "duplicate_header"),
            [
                {"kind": "duplicate_header", "line": 1, "name": "id", "indices": [0, 2]},
                {"kind": "duplicate_header", "line": 1, "name": "name", "indices": [1, 3]},
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(
            kinds(report, "high_null"),
            [{"kind": "high_null", "column": "b", "index": 1, "null_rate": 0.666667}],
        )
        self.assertEqual(kinds(profile_csv(text, null_threshold=0.9), "high_null"), [])

    def test_type_drift_rows(self) -> None:
        text = "n,d\n1,2024-01-01\n2,2024-01-02\noops,2024-01-03\n4,soon\n"
        report = profile_csv(text)
        self.assertEqual(
            kinds(report, "type_drift"),
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "column": "n",
                    "index": 0,
                    "expected": "int",
                    "actual": "string",
                    "value": "oops",
                },
                {
                    "kind": "type_drift",
                    "line": 5,
                    "column": "d",
                    "index": 1,
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "soon",
                },
            ],
        )
        self.assertEqual(column(report, "n")["max"], 4)

    def test_anomaly_ordering(self) -> None:
        text = "a,a\n1,\nx\n3,4\n"
        order = [(a["kind"], a.get("line")) for a in profile_csv(text)["anomalies"]]
        self.assertEqual(
            order,
            [
                ("duplicate_header", 1),
                ("ragged_row", 3),
                ("type_drift", 3),
                ("high_null", None),
            ],
        )


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "   \n\n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])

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

    def test_sniffs_delimiter(self) -> None:
        self.assertEqual(sniff_delimiter("a;b;c\n1;2;3\n"), ";")
        self.assertEqual(sniff_delimiter("a\tb\n1\t2\n"), "\t")
        self.assertEqual(sniff_delimiter("single\n1\n"), ",")
        report = profile_csv("x|y\n1|2\n")
        self.assertEqual(report["dialect"]["delimiter"], "|")
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])

    def test_deterministic_json_serializable(self) -> None:
        text = "a,b,a\n1,2.5,true\n2,,x\n,3,y,z\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
