import json
import unittest

from repo_ready.csv_profiler_d26o7b_063 import profile_csv


def col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_int_column(self) -> None:
        r = profile_csv("a\n1\n2\n-3\n")
        self.assertEqual(col(r, "a")["inferred_type"], "int")

    def test_float_column_absorbs_int(self) -> None:
        r = profile_csv("a\n1\n2.5\n3\n")
        c = col(r, "a")
        self.assertEqual(c["inferred_type"], "float")
        self.assertEqual(c["drift_count"], 0)
        self.assertEqual(r["anomalies"]["type_drift"], [])

    def test_bool_column(self) -> None:
        r = profile_csv("flag\nTrue\nfalse\n")
        c = col(r, "flag")
        self.assertEqual(c["inferred_type"], "bool")
        self.assertIsNone(c["min"])
        self.assertIsNone(c["max"])

    def test_string_column(self) -> None:
        r = profile_csv("name\nalice\nbob\n")
        self.assertEqual(col(r, "name")["inferred_type"], "string")

    def test_all_null_column_is_string(self) -> None:
        r = profile_csv("a,b\n,1\n,2\n")
        c = col(r, "a")
        self.assertEqual(c["inferred_type"], "string")
        self.assertEqual(c["null_rate"], 1.0)
        self.assertIsNone(c["min"])

    def test_null_and_distinct_counts(self) -> None:
        r = profile_csv("a,b\n1,x\n,y\n1,z\n 2 ,w\n")
        c = col(r, "a")
        self.assertEqual(c["null_count"], 1)
        self.assertEqual(c["null_rate"], 0.25)
        self.assertEqual(c["distinct_count"], 2)

    def test_numeric_bounds(self) -> None:
        r = profile_csv("a,b\n3,-1.5\n10,2\n-4,0.25\n")
        self.assertEqual(col(r, "a")["min"], -4)
        self.assertEqual(col(r, "a")["max"], 10)
        self.assertEqual(col(r, "b")["inferred_type"], "float")
        self.assertEqual(col(r, "b")["min"], -1.5)
        self.assertEqual(col(r, "b")["max"], 2.0)

    def test_quoted_fields_and_custom_delimiter(self) -> None:
        r = profile_csv('a;b\n"x;y";1\n', delimiter=";")
        self.assertEqual(r["column_count"], 2)
        self.assertEqual(col(r, "a")["distinct_count"], 1)
        self.assertEqual(col(r, "b")["inferred_type"], "int")


class TestMixedTypes(unittest.TestCase):
    def test_minority_string_is_drift_in_short_column(self) -> None:
        r = profile_csv("v\n1\n2\nx\n3\n")
        c = col(r, "v")
        self.assertEqual(c["inferred_type"], "int")
        self.assertEqual(c["drift_count"], 1)
        self.assertEqual(
            r["anomalies"]["type_drift"],
            [{"column": "v", "position": 1, "line": 4, "value": "x",
              "observed_type": "string"}],
        )

    def test_float_dominant_flags_string(self) -> None:
        r = profile_csv("v\n1.5\n2\nx\n")
        self.assertEqual(col(r, "v")["inferred_type"], "float")
        drift = r["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["value"]) for d in drift], [(4, "x")])

    def test_drift_lines_are_exact_and_sorted(self) -> None:
        # a: ints with one string at line 4; b: strings with one int at line 4
        r = profile_csv("a,b\n1,x\n2,y\nzz,3\n4,w\n")
        drift = r["anomalies"]["type_drift"]
        self.assertEqual(
            [(d["line"], d["column"], d["observed_type"]) for d in drift],
            [(4, "a", "string"), (4, "b", "int")],
        )

    def test_tie_breaks_toward_int(self) -> None:
        r = profile_csv("v\n1\nx\n")
        self.assertEqual(col(r, "v")["inferred_type"], "int")
        self.assertEqual(r["anomalies"]["type_drift"][0]["line"], 3)

    def test_iso_date_column_with_drift(self) -> None:
        r = profile_csv("d\n2024-01-05\n2023-12-31\nnot-a-date\n2024-02-30\n")
        c = col(r, "d")
        self.assertEqual(c["inferred_type"], "iso_date")
        self.assertEqual(c["min"], "2023-12-31")
        self.assertEqual(c["max"], "2024-01-05")
        self.assertEqual(
            [(d["line"], d["value"]) for d in r["anomalies"]["type_drift"]],
            [(4, "not-a-date"), (5, "2024-02-30")],
        )


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_reported_with_lines(self) -> None:
        r = profile_csv("a,b\n1,2\n3\n4,5,6\n7,8\n")
        self.assertEqual(
            r["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 2, "actual": 1},
             {"line": 4, "expected": 2, "actual": 3}],
        )
        self.assertEqual(r["row_count"], 2)

    def test_blank_lines_are_not_ragged_and_count_physically(self) -> None:
        r = profile_csv("a,b\n\n1,2\n1\n")
        self.assertEqual(r["anomalies"]["ragged_rows"],
                         [{"line": 4, "expected": 2, "actual": 1}])
        self.assertEqual(r["row_count"], 1)

    def test_multiline_quoted_field_line_numbers(self) -> None:
        r = profile_csv('a,b\n"x\ny",1\n3\n')
        self.assertEqual(r["anomalies"]["ragged_rows"][0]["line"], 4)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_headers_reported(self) -> None:
        r = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            r["anomalies"]["duplicate_headers"],
            [{"name": "id", "line": 1, "positions": [1, 3]}],
        )
        self.assertEqual([c["name"] for c in r["columns"]], ["id", "name", "id"])

    def test_no_duplicates_reports_nothing(self) -> None:
        r = profile_csv("a,b\n1,2\n")
        self.assertEqual(r["anomalies"]["duplicate_headers"], [])


class TestHighNull(unittest.TestCase):
    def test_high_null_columns(self) -> None:
        r = profile_csv("a,b,c\n1,,\n2,,x\n3,,\n4,5,\n")
        self.assertEqual(
            r["anomalies"]["high_null_columns"],
            [{"column": "b", "position": 2, "null_rate": 0.75},
             {"column": "c", "position": 3, "null_rate": 0.75}],
        )

    def test_threshold_is_strict(self) -> None:
        r = profile_csv("a,b\n1,x\n,y\n", null_threshold=0.5)
        self.assertEqual(r["anomalies"]["high_null_columns"], [])
        r = profile_csv("a,b\n1,x\n,y\n", null_threshold=0.4)
        self.assertEqual(len(r["anomalies"]["high_null_columns"]), 1)


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        r = profile_csv("")
        self.assertIsNone(r["header_line"])
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(r["anomalies"]["ragged_rows"], [])

    def test_blank_only_text(self) -> None:
        r = profile_csv("\n\n")
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["row_count"], 0)

    def test_header_only(self) -> None:
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(len(r["columns"]), 2)
        self.assertEqual(col(r, "a")["null_rate"], 0.0)
        self.assertEqual(col(r, "a")["inferred_type"], "string")


class TestDeterminismAndSerialization(unittest.TestCase):
    TEXT = "z,a,m\n1,2024-01-01,x\n,2024-01-02,2\nq,bad,3\n"

    def test_columns_follow_header_order(self) -> None:
        r = profile_csv(self.TEXT)
        self.assertEqual([c["name"] for c in r["columns"]], ["z", "a", "m"])
        self.assertEqual([c["position"] for c in r["columns"]], [1, 2, 3])

    def test_repeated_runs_identical_and_json_serializable(self) -> None:
        first = profile_csv(self.TEXT)
        second = profile_csv(self.TEXT)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True),
                         json.dumps(second, sort_keys=True))

    def test_report_contains_required_fields(self) -> None:
        c = col(profile_csv(self.TEXT), "m")
        for key in ("inferred_type", "null_count", "null_rate",
                    "distinct_count", "min", "max", "drift_count"):
            self.assertIn(key, c)


if __name__ == "__main__":
    unittest.main()
