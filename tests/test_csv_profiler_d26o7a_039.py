import json
import unittest

from repo_ready.csv_profiler_d26o7a_039 import profile_csv


def _column(report, name):
    return next(column for column in report["columns"] if column["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "3,1.5,true,2024-02-29,beta\n"
            "1,2,false,2023-12-31,alpha\n"
            "2,-0.25,TRUE,2024-01-15,beta\n"
        )
        report = profile_csv(text)
        columns = report["columns"]
        self.assertEqual([c["name"] for c in columns], ["id", "price", "active", "joined", "label"])
        self.assertEqual([c["index"] for c in columns], [0, 1, 2, 3, 4])
        self.assertEqual(
            [c["type"] for c in columns], ["int", "float", "bool", "iso_date", "string"]
        )
        self.assertEqual((columns[0]["min"], columns[0]["max"]), (1, 3))
        self.assertEqual((columns[1]["min"], columns[1]["max"]), (-0.25, 2.0))
        self.assertEqual((columns[2]["min"], columns[2]["max"]), (False, True))
        self.assertEqual((columns[3]["min"], columns[3]["max"]), ("2023-12-31", "2024-02-29"))
        self.assertEqual((columns[4]["min"], columns[4]["max"]), ("alpha", "beta"))
        self.assertEqual(columns[4]["distinct_count"], 2)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates_must_be_valid_calendar_dates(self) -> None:
        text = "when\n2023-02-28\n2023-02-29\n2023-03-01\n"
        report = profile_csv(text)
        column = _column(report, "when")
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-02-28", "2023-03-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 3,
                    "column": "when",
                    "index": 0,
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "2023-02-29",
                }
            ],
        )

    def test_mixed_types_report_drift_rows(self) -> None:
        text = "qty,code\n1,a\n2,b\nmany,7\n4,c\n2.5,d\n"
        report = profile_csv(text)
        qty = _column(report, "qty")
        self.assertEqual(qty["type"], "float")
        self.assertEqual((qty["min"], qty["max"]), (1.0, 4.0))
        self.assertEqual(qty["distinct_count"], 5)
        self.assertEqual(_column(report, "code")["type"], "string")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["column"], d["actual"]) for d in drift], [(4, "qty", "string")])

    def test_tied_kinds_fall_back_to_string(self) -> None:
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(_column(report, "v")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])


class TestNulls(unittest.TestCase):
    def test_null_rates_and_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,null\n4,5\n"
        report = profile_csv(text)
        b = _column(report, "b")
        self.assertEqual(b["null_count"], 3)
        self.assertEqual(b["null_rate"], 0.75)
        self.assertEqual(b["type"], "int")
        self.assertEqual(_column(report, "a")["null_rate"], 0.0)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "index": 1, "null_rate": 0.75, "lines": [2, 3, 4]}],
        )

    def test_threshold_is_configurable(self) -> None:
        text = 'a\n1\n\n""\n'
        self.assertEqual(profile_csv(text, delimiter=",")["anomalies"]["high_null_columns"], [])
        report = profile_csv(text, delimiter=",", null_threshold=0.4)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "a", "index": 0, "null_rate": 0.5, "lines": [4]}],
        )


class TestStructuralAnomalies(unittest.TestCase):
    def test_ragged_rows_with_line_numbers(self) -> None:
        text = "a,b,c\n1,2,3\n\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 4, "expected": 3, "actual": 2},
                {"line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_multiline_quoted_field_reports_start_line(self) -> None:
        text = 'a,b\n1,"two\nlines"\n3\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])

    def test_duplicate_headers(self) -> None:
        text = "id, name,id,name ,x\n1,a,2,b,c\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 1, "name": "id", "indices": [0, 2]},
                {"line": 1, "name": "name", "indices": [1, 3]},
            ],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id", "name", "x"])
        self.assertEqual(report["columns"][2]["min"], 2)

    def test_header_after_leading_blank_lines(self) -> None:
        report = profile_csv("\n\na,a\n1,2\n")
        self.assertEqual(report["anomalies"]["duplicate_headers"], [{"line": 3, "name": "a", "indices": [0, 1]}])


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(
                report["anomalies"],
                {"ragged_rows": [], "duplicate_headers": [], "high_null_columns": [], "type_drift": []},
            )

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

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "string"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "a,b,a\n1,x\n2.5,y,z\nfoo,,1e400\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first), profile_csv(text))


if __name__ == "__main__":
    unittest.main()
