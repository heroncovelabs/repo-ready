import json
import unittest

from repo_ready.csv_profiler_d26o8a_178 import classify_value, profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


def kinds(report: dict, kind: str) -> list[dict]:
    return [a for a in report["anomalies"] if a["kind"] == kind]


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        cases = {
            "": None,
            "NULL": None,
            "n/a": None,
            "True": "bool",
            "false": "bool",
            "-42": "int",
            "3.5": "float",
            "1e3": "float",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "inf": "string",
            "hello": "string",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(classify_value(value), expected)


class TestEmptyInput(unittest.TestCase):
    def test_empty_text(self) -> None:
        self.assertEqual(
            profile_csv(""),
            {
                "dialect": {"delimiter": ",", "quotechar": '"'},
                "header": [],
                "row_count": 0,
                "columns": [],
                "anomalies": [],
            },
        )

    def test_blank_lines_only(self) -> None:
        report = profile_csv("\n\n  \n")
        self.assertEqual(report["header"], [])
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["header"], ["a", "b"])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            column(report, "a"),
            {
                "position": 1,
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


class TestTypeInference(unittest.TestCase):
    TEXT = (
        "id,score,active,joined,name\n"
        "1,2.5,true,2024-01-31,Ann\n"
        "2,3,False,2023-12-01,Bob\n"
        "3,-1.25,true,2024-06-15,Ann\n"
    )

    def test_column_profiles(self) -> None:
        report = profile_csv(self.TEXT)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [(c["name"], c["type"]) for c in report["columns"]],
            [
                ("id", "int"),
                ("score", "float"),
                ("active", "bool"),
                ("joined", "iso_date"),
                ("name", "string"),
            ],
        )
        ids = column(report, "id")
        self.assertEqual((ids["min"], ids["max"]), (1, 3))
        score = column(report, "score")
        self.assertEqual((score["min"], score["max"]), (-1.25, 3.0))
        active = column(report, "active")
        self.assertEqual((active["min"], active["max"]), (False, True))
        self.assertEqual(active["distinct_count"], 2)
        name = column(report, "name")
        self.assertEqual(name["distinct_count"], 2)
        self.assertEqual((name["min"], name["max"]), ("Ann", "Bob"))
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("d\n2024-03-01\n2023-11-30\n\n2024-02-29\n")
        joined = column(report, "d")
        self.assertEqual(joined["type"], "iso_date")
        self.assertEqual((joined["min"], joined["max"]), ("2023-11-30", "2024-03-01"))

    def test_invalid_date_is_drift(self) -> None:
        report = profile_csv("d\n2024-03-01\n2024-13-01\n2024-04-01\n")
        self.assertEqual(column(report, "d")["type"], "iso_date")
        self.assertEqual([a["line"] for a in kinds(report, "type_drift")], [3])

    def test_mixed_types_drift_with_line_numbers(self) -> None:
        text = "id,qty\n1,5\n2,abc\n3,7\nx,8\n5,true\n"
        report = profile_csv(text)
        qty = column(report, "qty")
        self.assertEqual(qty["type"], "int")
        self.assertEqual((qty["min"], qty["max"]), (5, 8))
        drift = kinds(report, "type_drift")
        self.assertEqual(
            [(a["line"], a["column"]) for a in drift], [(3, 2), (5, 1), (6, 2)]
        )
        self.assertIn("expected int, found string 'abc'", drift[0]["message"])

    def test_tied_kinds_fall_back_to_string(self) -> None:
        report = profile_csv("v\n1\nyes\n")
        self.assertEqual(column(report, "v")["type"], "string")
        self.assertEqual(kinds(report, "type_drift"), [])

    def test_nulls_and_high_null(self) -> None:
        report = profile_csv("a,b\n1,\n2,NULL\n3,x\n4,\n")
        b = column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(b["distinct_count"], 1)
        high = kinds(report, "high_null")
        self.assertEqual([(a["line"], a["column"]) for a in high], [(None, 2)])

    def test_high_null_threshold(self) -> None:
        text = "a,b\n1,\n2,x\n"
        self.assertEqual(len(kinds(profile_csv(text), "high_null")), 1)
        self.assertEqual(
            kinds(profile_csv(text, high_null_threshold=0.6), "high_null"), []
        )


class TestStructuralAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n")
        ragged = kinds(report, "ragged_row")
        self.assertEqual([a["line"] for a in ragged], [3, 5])
        self.assertEqual(ragged[0]["message"], "expected 3 fields, found 2")
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_multiline_quoted_field_uses_start_line(self) -> None:
        text = 'a,b\n1,"two\nlines"\n3\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual([a["line"] for a in kinds(report, "ragged_row")], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id, name\n1,a,2,b\n")
        dupes = kinds(report, "duplicate_header")
        self.assertEqual(
            [(a["line"], a["column"]) for a in dupes], [(2, 3), (2, 4)]
        )
        self.assertIn("[1, 3]", dupes[0]["message"])
        self.assertEqual(
            [c["position"] for c in report["columns"]], [1, 2, 3, 4]
        )


class TestDialectAndDeterminism(unittest.TestCase):
    def test_sniffs_semicolon(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["header"], ["a", "b"])

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(column(report, "b")["type"], "int")

    def test_report_is_json_serializable_and_stable(self) -> None:
        text = "z,a,a\n1,x,2024-01-01\n2\nfoo,,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        report = json.loads(first)
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "a"])
        self.assertEqual(
            [a["kind"] for a in report["anomalies"]],
            [
                "duplicate_header",
                "ragged_row",
                "type_drift",
                "high_null",
                "high_null",
            ],
        )


if __name__ == "__main__":
    unittest.main()
