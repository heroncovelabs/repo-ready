import json
import unittest

from repo_ready.csv_profiler_d24e1_245 import profile_csv

REPORT_KEYS = {"dialect", "header_line", "row_count", "column_count", "columns", "issues"}
COLUMN_KEYS = {
    "index",
    "name",
    "type",
    "null_count",
    "null_rate",
    "distinct_count",
    "min",
    "max",
}
ISSUE_KEYS = {"kind", "line", "column", "message"}


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


def issues_of(report: dict, kind: str) -> list[tuple[int, int | None]]:
    return [(i["line"], i["column"]) for i in report["issues"] if i["kind"] == kind]


class ProfileCsvTestCase(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "3,1.5,true,2024-01-31,beta\n"
            "1,2,False,2023-12-01,alpha\n"
            "2,-0.25,TRUE,2024-02-29,gamma\n"
        )
        report = profile_csv(text)

        self.assertEqual(set(report), REPORT_KEYS)
        self.assertEqual(report["dialect"], {"delimiter": ","})
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual(report["issues"], [])
        self.assertEqual(
            [(c["index"], c["name"], c["type"]) for c in report["columns"]],
            [
                (1, "id", "int"),
                (2, "price", "float"),
                (3, "active", "bool"),
                (4, "joined", "iso_date"),
                (5, "label", "string"),
            ],
        )
        for col in report["columns"]:
            self.assertEqual(set(col), COLUMN_KEYS)
            self.assertEqual(col["distinct_count"], 3)
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        self.assertEqual(
            (column(report, "price")["min"], column(report, "price")["max"]), (-0.25, 2.0)
        )
        self.assertEqual(
            (column(report, "active")["min"], column(report, "active")["max"]), (False, True)
        )
        self.assertEqual(
            (column(report, "label")["min"], column(report, "label")["max"]), ("alpha", "gamma")
        )

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-02-28\n2024-02-30\n2024-12-31\n"
        report = profile_csv(text)
        day = column(report, "day")

        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-02-28", "2024-12-31"))
        # 2024-02-30 is not a real date, so it drifts to string.
        self.assertEqual(issues_of(report, "type_drift"), [(4, 1)])

    def test_mixed_types_report_type_drift(self) -> None:
        text = "qty,flag\n1,true\n2,yes\nthree,false\n4,\n"
        report = profile_csv(text)

        self.assertEqual(column(report, "qty")["type"], "int")
        self.assertEqual((column(report, "qty")["min"], column(report, "qty")["max"]), (1, 4))
        self.assertEqual(column(report, "flag")["type"], "bool")
        self.assertEqual(issues_of(report, "type_drift"), [(3, 2), (4, 1)])
        drift = report["issues"][0]
        self.assertEqual(set(drift), ISSUE_KEYS)
        self.assertIn("'yes'", drift["message"])

    def test_int_and_float_merge_to_float(self) -> None:
        report = profile_csv("x\n1\n2.5\n3\n")
        x = column(report, "x")
        self.assertEqual(x["type"], "float")
        self.assertEqual((x["min"], x["max"]), (1.0, 3.0))
        self.assertEqual(report["issues"], [])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)

        self.assertEqual(issues_of(report, "ragged_row"), [(3, None), (4, None)])
        self.assertIn("expected 3 fields, found 2", report["issues"][0]["message"])
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_line_numbers_account_for_blank_and_multiline_records(self) -> None:
        text = 'a,b\n\n"multi\nline",1\n\nx,oops\n'
        report = profile_csv(text)

        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(issues_of(report, "type_drift"), [(6, 2)])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id, name\n1,a,2,b\n")

        self.assertEqual(issues_of(report, "duplicate_header"), [(1, 3), (1, 4)])
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id", "name"])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,null\n4,7\n"
        report = profile_csv(text)

        b = column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(issues_of(report, "high_null"), [(1, 2)])
        self.assertEqual(issues_of(profile_csv(text, null_threshold=0.8), "high_null"), [])

    def test_all_null_column_is_string_without_bounds(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        b = column(report, "b")
        self.assertEqual(
            (b["type"], b["min"], b["max"], b["distinct_count"]), ("string", None, None, 0)
        )

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["header_line"], None)
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["issues"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["issues"], [])

    def test_sniffs_and_accepts_delimiter(self) -> None:
        text = "a;b\n1;2\n3;4\n"
        self.assertEqual(profile_csv(text)["dialect"], {"delimiter": ";"})
        self.assertEqual(profile_csv(text)["column_count"], 2)
        self.assertEqual(profile_csv(text, delimiter=",")["column_count"], 1)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "b,a,b\n1,x,2024-01-01\n,y\nz,2,3\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        report = json.loads(first)
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3])
        positions = [(i["line"], i["column"] or 0, i["kind"]) for i in report["issues"]]
        self.assertEqual(positions, sorted(positions))


if __name__ == "__main__":
    unittest.main()
