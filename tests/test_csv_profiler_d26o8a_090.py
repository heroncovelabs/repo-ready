import json
import unittest

from repo_ready.csv_profiler_d26o8a_090 import classify_value, profile_csv


def _column(report, name):
    return next(column for column in report["columns"] if column["name"] == name)


def _anomalies(report, kind):
    return [item for item in report["anomalies"] if item["kind"] == kind]


class TestClassifyValue(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-3.5e2"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("inf"), "string")


class TestProfileCsv(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,2.5,true,2024-01-03,bob\n"
            "2,10,false,2023-12-31,alice\n"
            "3,,true,2024-06-01,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["dialect"]["delimiter"], ",")
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [column["name"] for column in report["columns"]],
            ["id", "price", "active", "joined", "name"],
        )
        self.assertEqual(
            _column(report, "id"),
            {
                "index": 0,
                "name": "id",
                "type": "int",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 3,
                "min": 1,
                "max": 3,
            },
        )
        price = _column(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual((price["min"], price["max"]), (2.5, 10.0))
        self.assertEqual(price["null_rate"], 0.333333)
        self.assertEqual(_column(report, "active")["type"], "bool")
        self.assertEqual(_column(report, "name")["distinct_count"], 2)
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-10\n2023-11-05\n2024-01-01\n")
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-11-05", "2024-03-10"))

    def test_mixed_types_report_type_drift(self) -> None:
        text = "qty,note\n1,a\n2,b\nmany,c\n4,d\n"
        report = profile_csv(text)
        qty = _column(report, "qty")
        self.assertEqual(qty["type"], "string")
        self.assertEqual((qty["min"], qty["max"]), ("1", "many"))
        self.assertEqual(
            _anomalies(report, "type_drift"),
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "column_index": 0,
                    "name": "qty",
                    "expected_type": "int",
                    "actual_type": "string",
                    "value": "many",
                }
            ],
        )

    def test_ints_mixed_with_floats_do_not_drift(self) -> None:
        report = profile_csv("x\n1\n2.5\n3\n")
        self.assertEqual(_column(report, "x")["type"], "float")
        self.assertEqual(report["anomalies"], [])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = _anomalies(report, "ragged_row")
        self.assertEqual(
            [(item["line"], item["actual_cells"]) for item in ragged],
            [(3, 2), (4, 4)],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_line_numbers_account_for_blank_and_multiline_records(self) -> None:
        text = 'a,b\n1,"two\nlines"\n\n3\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        ragged = _anomalies(report, "ragged_row")
        self.assertEqual([item["line"] for item in ragged], [5])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id\n1,x,2\n")
        self.assertEqual(
            _anomalies(report, "duplicate_header"),
            [
                {
                    "kind": "duplicate_header",
                    "line": 1,
                    "column_index": 0,
                    "name": "id",
                    "column_indexes": [0, 2],
                }
            ],
        )
        self.assertEqual(len(report["columns"]), 3)

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n"
        report = profile_csv(text)
        high_null = _anomalies(report, "high_null")
        self.assertEqual(len(high_null), 1)
        self.assertEqual(high_null[0]["name"], "b")
        self.assertEqual(high_null[0]["line"], 1)
        self.assertEqual(high_null[0]["null_lines"], [2, 3])
        self.assertEqual(profile_csv(text, null_threshold=0.7)["anomalies"], [])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])

    def test_header_only_input(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(_column(report, "a")["null_rate"], 0.0)
        self.assertIsNone(_column(report, "a")["min"])

    def test_sniffs_and_overrides_delimiter(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n3;4\n")["dialect"]["delimiter"], ";")
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report["column_count"], 2)

    def test_rejects_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,id,when\n1,x,2024-01-01\n2\nz,y,2024-01-02\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        lines = [item["line"] for item in profile_csv(text)["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
