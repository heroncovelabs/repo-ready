import json
import unittest

from repo_ready.csv_profiler_m23_b09 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


def kinds(report: dict) -> list[tuple[str, int]]:
    return [(a["kind"], a["line"]) for a in report["anomalies"]]


class TestTypeInference(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2.25,false,2023-12-31,beta\n"
            "3,,yes,2024-03-04,alpha\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["header"], ["id", "price", "active", "joined", "name"])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(column(report, "id")["type"], "int")
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        price = column(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual((price["min"], price["max"]), (1.5, 2.25))
        self.assertEqual(price["null_count"], 1)
        self.assertEqual(price["null_rate"], 0.3333)
        self.assertEqual(column(report, "active")["type"], "bool")
        self.assertIsNone(column(report, "active")["min"])
        self.assertEqual(column(report, "joined")["type"], "iso_date")
        joined = column(report, "joined")
        self.assertEqual((joined["min"], joined["max"]), ("2023-12-31", "2024-03-04"))
        name = column(report, "name")
        self.assertEqual(name["type"], "string")
        self.assertEqual(name["distinct_count"], 2)
        self.assertEqual(report["anomalies"], [])

    def test_all_null_column_is_empty(self) -> None:
        report = profile_csv("a,b\n1,\n2,  \n")
        empty = column(report, "b")
        self.assertEqual(empty["type"], "empty")
        self.assertEqual(empty["null_count"], 2)
        self.assertEqual(empty["null_rate"], 1.0)
        self.assertEqual(empty["distinct_count"], 0)

    def test_iso_date_rejects_impossible_dates(self) -> None:
        report = profile_csv("d\n2024-02-29\n2023-02-30\n2024-05-01\n")
        self.assertEqual(column(report, "d")["type"], "iso_date")
        self.assertEqual(kinds(report), [("type_drift", 3)])

    def test_semicolon_dialect_is_sniffed(self) -> None:
        report = profile_csv("x;y\n1;2\n3;4\n5;6\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["header"], ["x", "y"])
        self.assertEqual(column(report, "x")["max"], 5)


class TestAnomalies(unittest.TestCase):
    def test_ragged_row_reports_line(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n10,11,12\n")
        self.assertEqual(kinds(report), [("ragged_row", 3), ("ragged_row", 4)])
        self.assertEqual(report["anomalies"][0]["detail"], "expected 3 fields, got 2")
        self.assertEqual(report["row_count"], 2)

    def test_duplicate_header_reported_once_per_name(self) -> None:
        report = profile_csv("a,b,a,a\n1,2,3,4\n")
        self.assertEqual(kinds(report), [("duplicate_header", 1)])
        self.assertIn("'a' appears 3 times", report["anomalies"][0]["detail"])
        self.assertEqual(report["header"], ["a", "b", "a", "a"])

    def test_high_null_column_uses_threshold(self) -> None:
        text = "k,v\n1,\n2,\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(kinds(report), [("high_null_column", 1)])
        self.assertEqual(column(report, "v")["null_rate"], 0.6667)
        self.assertEqual(profile_csv(text, high_null_threshold=0.7)["anomalies"], [])

    def test_type_drift_reports_exact_line(self) -> None:
        text = "n\n1\n2\nthree\n4\n5\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(kinds(report), [("type_drift", 4)])
        self.assertEqual(report["anomalies"][0]["detail"], "column 'n' expects int, got 'three'")

    def test_blank_lines_are_skipped_but_counted_in_line_numbers(self) -> None:
        report = profile_csv("a,b\n\n1,2\n\n3\n")
        self.assertEqual(kinds(report), [("ragged_row", 5)])
        self.assertEqual(report["row_count"], 1)

    def test_anomalies_sorted_by_line(self) -> None:
        report = profile_csv("a,a\n1\nx,y,z\n")
        self.assertEqual(kinds(report), [("duplicate_header", 1), ("ragged_row", 2), ("ragged_row", 3)])


class TestEmptyAndValidation(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["header"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["type"], "empty")
        self.assertEqual(column(report, "a")["null_rate"], 0.0)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n")  # type: ignore[arg-type]

    def test_rejects_bad_threshold(self) -> None:
        for bad in (-0.1, 1.5, True, "0.5"):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                profile_csv("a\n1\n", high_null_threshold=bad)  # type: ignore[arg-type]


class TestDeterminism(unittest.TestCase):
    def test_json_serializable_and_stable(self) -> None:
        text = "a,b\n1,x\n2\n"
        first = profile_csv(text)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(profile_csv(text), sort_keys=True))
        self.assertEqual([c["name"] for c in first["columns"]], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
