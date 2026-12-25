import json
import unittest

from repo_ready.csv_profiler_d24e1_157 import profile_csv, sniff_dialect


def column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


def kinds(report: dict) -> list[tuple[str, int]]:
    return [(a["kind"], a["line"]) for a in report["anomalies"]]


class TestSniffDialect(unittest.TestCase):
    def test_detects_common_delimiters(self) -> None:
        self.assertEqual(sniff_dialect("a;b;c\n1;2;3\n")["delimiter"], ";")
        self.assertEqual(sniff_dialect("a\tb\n1\t2\n")["delimiter"], "\t")
        self.assertEqual(sniff_dialect("a|b\n1|2\n")["delimiter"], "|")
        self.assertEqual(sniff_dialect("a,b\n1,2\n")["delimiter"], ",")

    def test_falls_back_to_comma(self) -> None:
        self.assertEqual(sniff_dialect("")["delimiter"], ",")
        self.assertEqual(sniff_dialect("single\nvalue\n")["delimiter"], ",")

    def test_line_terminator(self) -> None:
        self.assertEqual(sniff_dialect("a,b\r\n1,2\r\n")["line_terminator"], "\r\n")
        self.assertEqual(sniff_dialect("a,b\n1,2\n")["line_terminator"], "\n")
        self.assertEqual(sniff_dialect("a,b\n1,2\n")["quotechar"], '"')

    def test_rejects_non_text(self) -> None:
        with self.assertRaises(TypeError):
            sniff_dialect(b"a,b\n")  # type: ignore[arg-type]


class TestMixedTypes(unittest.TestCase):
    TEXT = "flag,n,x,s\ntrue,1,1.5,a\nFalse,2,,b\n,3,2,a\n"

    def test_types_nulls_distinct_and_bounds(self) -> None:
        report = profile_csv(self.TEXT)
        flag = column(report, "flag")
        self.assertEqual(flag["type"], "bool")
        self.assertEqual((flag["null_count"], flag["null_rate"]), (1, 0.333333))
        self.assertEqual((flag["distinct_count"], flag["min"], flag["max"]), (2, None, None))

        n = column(report, "n")
        self.assertEqual((n["type"], n["null_count"], n["distinct_count"]), ("int", 0, 3))
        self.assertEqual((n["min"], n["max"]), (1, 3))

        x = column(report, "x")
        self.assertEqual(x["type"], "float")
        self.assertEqual((x["null_count"], x["min"], x["max"]), (1, 1.5, 2.0))

        s = column(report, "s")
        self.assertEqual((s["type"], s["distinct_count"], s["min"], s["max"]), ("string", 2, "a", "b"))

    def test_columns_in_header_order_and_no_anomalies(self) -> None:
        report = profile_csv(self.TEXT)
        self.assertEqual([c["name"] for c in report["columns"]], ["flag", "n", "x", "s"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3])
        self.assertEqual(report["anomalies"], [])
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["data_rows"], 3)

    def test_high_null_column_threshold(self) -> None:
        report = profile_csv(self.TEXT, high_null_threshold=0.3)
        self.assertEqual(
            [(a["kind"], a["column"], a["line"]) for a in report["anomalies"]],
            [("high_null_column", "flag", 1), ("high_null_column", "x", 1)],
        )

    def test_json_serializable_and_deterministic(self) -> None:
        first = profile_csv(self.TEXT)
        self.assertEqual(json.loads(json.dumps(first)), first)
        self.assertEqual(first, profile_csv(self.TEXT))


class TestRaggedAndDrift(unittest.TestCase):
    def test_ragged_rows_with_exact_lines(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(kinds(report), [("ragged_row", 3), ("ragged_row", 4)])
        self.assertEqual(report["data_rows"], 3)
        c = column(report, "c")
        self.assertEqual((c["null_count"], c["null_rate"]), (1, 0.333333))
        self.assertEqual(column(report, "a")["type"], "int")

    def test_type_drift_line_and_value(self) -> None:
        report = profile_csv("v\n1\n2\nabc\n3\n")
        self.assertEqual(column(report, "v")["type"], "int")
        (anomaly,) = report["anomalies"]
        self.assertEqual(anomaly["kind"], "type_drift")
        self.assertEqual(anomaly["line"], 4)
        self.assertEqual(anomaly["column"], "v")
        self.assertEqual(anomaly["detail"], "value 'abc' is not int")

    def test_blank_lines_are_skipped_but_counted(self) -> None:
        report = profile_csv("a\n\n1\n")
        self.assertEqual(report["data_rows"], 1)
        self.assertEqual(report["anomalies"], [])
        self.assertEqual(column(report, "a")["min"], 1)

    def test_bool_drift(self) -> None:
        report = profile_csv("ok\ntrue\nFALSE\nyes\n")
        self.assertEqual(column(report, "ok")["type"], "bool")
        self.assertEqual(kinds(report), [("type_drift", 4)])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reported_on_header_line(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(kinds(report), [("duplicate_header", 1)])
        anomaly = report["anomalies"][0]
        self.assertEqual((anomaly["column"], anomaly["index"]), ("id", 2))
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])

    def test_triple_header_reports_two_extra_occurrences(self) -> None:
        report = profile_csv("x,x,x\n1,2,3\n")
        self.assertEqual(kinds(report), [("duplicate_header", 1), ("duplicate_header", 1)])


class TestIsoDates(unittest.TestCase):
    def test_iso_date_column_bounds(self) -> None:
        report = profile_csv("d\n2024-01-05\n2023-12-31\n2024-01-05\n")
        d = column(report, "d")
        self.assertEqual(d["type"], "iso_date")
        self.assertEqual((d["min"], d["max"], d["distinct_count"]), ("2023-12-31", "2024-01-05", 2))

    def test_impossible_date_is_string(self) -> None:
        report = profile_csv("d\n2024-02-30\n2024-01-01\n")
        self.assertEqual(column(report, "d")["type"], "iso_date")
        self.assertEqual(kinds(report), [("type_drift", 2)])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["header_line"], None)
        self.assertEqual(report["data_rows"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["data_rows"], 0)
        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertIsNone(report["columns"][0]["min"])

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(None)  # type: ignore[arg-type]
        for bad in (-0.1, 1.5, float("nan")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv("a\n1\n", high_null_threshold=bad)
        with self.assertRaises(TypeError):
            profile_csv("a\n1\n", high_null_threshold=True)


if __name__ == "__main__":
    unittest.main()
