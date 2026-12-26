import json
import unittest

from repo_ready.csv_profiler_d26o8b_003 import profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class TestProfileTypes(unittest.TestCase):
    def test_mixed_types_and_stats(self) -> None:
        text = (
            "id,price,active,created,label\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2,false,2023-12-31,beta\n"
            "3,,TRUE,2024-05-01,alpha\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])

        cid = _col(report, "id")
        self.assertEqual(cid["type"], "int")
        self.assertEqual((cid["min"], cid["max"]), (1, 3))
        self.assertEqual(cid["null_count"], 0)
        self.assertEqual(cid["null_rate"], 0.0)
        self.assertEqual(cid["distinct_count"], 3)

        price = _col(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual((price["min"], price["max"]), (1.5, 2.0))
        self.assertEqual(price["null_count"], 1)
        self.assertAlmostEqual(price["null_rate"], 1 / 3, places=5)
        self.assertEqual(price["distinct_count"], 2)

        active = _col(report, "active")
        self.assertEqual(active["type"], "bool")
        self.assertEqual((active["min"], active["max"]), (False, True))

        created = _col(report, "created")
        self.assertEqual(created["type"], "iso_date")
        self.assertEqual((created["min"], created["max"]), ("2023-12-31", "2024-05-01"))

        label = _col(report, "label")
        self.assertEqual(label["type"], "string")
        self.assertEqual((label["min"], label["max"]), ("alpha", "beta"))
        self.assertEqual(label["distinct_count"], 2)
        self.assertEqual(report["anomalies"]["type_drift_rows"], [])

    def test_int_and_float_widen_to_float(self) -> None:
        report = profile_csv("x\n1\n2.5\n")
        self.assertEqual(_col(report, "x")["type"], "float")

    def test_tie_between_kinds_is_string(self) -> None:
        report = profile_csv("x\n1\nabc\n")
        self.assertEqual(_col(report, "x")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift_rows"], [])

    def test_invalid_date_is_string(self) -> None:
        report = profile_csv("d\n2024-02-30\n2024-01-01\n2024-01-02\n")
        col = _col(report, "d")
        self.assertEqual(col["type"], "iso_date")
        drift = report["anomalies"]["type_drift_rows"]
        self.assertEqual([(d["line"], d["value"]) for d in drift], [(2, "2024-02-30")])

    def test_invalid_date_tie_is_string(self) -> None:
        report = profile_csv("d\n2024-02-30\n2024-01-01\n")
        self.assertEqual(_col(report, "d")["type"], "string")

    def test_non_finite_and_underscore_numbers_are_strings(self) -> None:
        report = profile_csv("x\nnan\ninf\n1_000\n1e400\n")
        self.assertEqual(_col(report, "x")["type"], "string")

    def test_all_null_column_is_string_with_no_bounds(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        col = _col(report, "b")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 1.0)
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])
        self.assertEqual(col["distinct_count"], 0)

    def test_values_are_stripped(self) -> None:
        report = profile_csv("n\n  7 \n 3\n")
        col = _col(report, "n")
        self.assertEqual(col["type"], "int")
        self.assertEqual((col["min"], col["max"]), (3, 7))


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_have_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )
        # short row padded with a null for statistics
        self.assertEqual(_col(report, "c")["null_count"], 1)

    def test_ragged_line_numbers_account_for_blank_and_quoted_newlines(self) -> None:
        text = 'a,b\n\n"x\ny",2\n1\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 5, "expected": 2, "actual": 1}],
        )

    def test_crlf_line_numbers(self) -> None:
        report = profile_csv("a,b\r\n1,2\r\n3\r\n")
        self.assertEqual(report["anomalies"]["ragged_rows"][0]["line"], 3)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "line": 1, "indices": [0, 2]}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])

    def test_no_duplicate_headers(self) -> None:
        report = profile_csv("a,b\n1,2\n")
        self.assertEqual(report["anomalies"]["duplicate_headers"], [])

    def test_high_null_columns(self) -> None:
        text = "a,b,c\n1,,\n2,,x\n3,,y\n4,5,z\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"name": "b", "index": 1, "null_rate": 0.75}],
        )

    def test_high_null_threshold_is_configurable(self) -> None:
        text = "a,b\n1,\n2,x\n"
        self.assertEqual(profile_csv(text)["anomalies"]["high_null_columns"], [
            {"name": "b", "index": 1, "null_rate": 0.5}
        ])
        self.assertEqual(
            profile_csv(text, null_threshold=0.6)["anomalies"]["high_null_columns"], []
        )

    def test_type_drift_rows_have_exact_lines(self) -> None:
        text = "id,amount\n1,10\n2,20\n\n3,oops\n4,30\n"
        report = profile_csv(text)
        self.assertEqual(_col(report, "amount")["type"], "int")
        self.assertEqual(
            report["anomalies"]["type_drift_rows"],
            [
                {
                    "line": 5,
                    "column": "amount",
                    "index": 1,
                    "value": "oops",
                    "expected_type": "int",
                    "actual_type": "string",
                }
            ],
        )
        self.assertEqual(_col(report, "amount")["max"], 30)

    def test_float_column_accepts_int_cells_without_drift(self) -> None:
        report = profile_csv("x\n1.5\n2\n3\n")
        self.assertEqual(report["anomalies"]["type_drift_rows"], [])

    def test_bool_column_drift(self) -> None:
        report = profile_csv("f\ntrue\nfalse\n2024-01-01\n")
        drift = report["anomalies"]["type_drift_rows"]
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["actual_type"], "iso_date")

    def test_custom_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n", delimiter=";")
        self.assertEqual(_col(report, "b")["type"], "int")


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(
            report["anomalies"],
            {
                "ragged_rows": [],
                "duplicate_headers": [],
                "high_null_columns": [],
                "type_drift_rows": [],
            },
        )

    def test_blank_lines_only(self) -> None:
        report = profile_csv("\n\n\n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 2)
        col = _col(report, "a")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 0.0)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_blank_lines_are_not_ragged(self) -> None:
        report = profile_csv("a,b\n\n1,2\n\n")
        self.assertEqual(report["anomalies"]["ragged_rows"], [])
        self.assertEqual(report["row_count"], 1)


class TestOutputAndErrors(unittest.TestCase):
    def test_json_serialisable_and_deterministic(self) -> None:
        text = "b,a\n2,x\n1,y\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        dumped = json.dumps(first, sort_keys=True, allow_nan=False)
        self.assertEqual(json.loads(dumped), first)
        self.assertEqual([c["name"] for c in first["columns"]], ["b", "a"])

    def test_type_errors(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n1,2\n")  # type: ignore[arg-type]

    def test_bad_delimiter(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", delimiter="")
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", delimiter=";;")

    def test_bad_null_threshold(self) -> None:
        for bad in (-0.1, 1.5, True, "0.5"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    profile_csv("a\n1\n", null_threshold=bad)  # type: ignore[arg-type]

    def test_malformed_csv_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n" + "x" * 131073 + "\n")


if __name__ == "__main__":
    unittest.main()
