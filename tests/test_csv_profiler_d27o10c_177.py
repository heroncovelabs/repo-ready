import json
import unittest

from repo_ready.csv_profiler_d27o10c_177 import profile_csv, sniff_dialect


def col(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


class TestProfileTypes(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2,false,2024-03-04,beta\n"
            "3,,TRUE,2023-12-31,alpha\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["header"], ["id", "price", "active", "joined", "label"])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(col(report, "id")["type"], "int")
        self.assertEqual((col(report, "id")["min"], col(report, "id")["max"]), (1, 3))
        price = col(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual((price["min"], price["max"]), (1.5, 2.0))
        self.assertEqual(price["null_count"], 1)
        self.assertAlmostEqual(price["null_rate"], 1 / 3, places=6)
        self.assertEqual(col(report, "active")["type"], "bool")
        self.assertEqual(col(report, "active")["distinct_count"], 2)
        self.assertEqual(col(report, "joined")["type"], "iso_date")
        self.assertEqual(
            (col(report, "joined")["min"], col(report, "joined")["max"]),
            ("2023-12-31", "2024-03-04"),
        )
        label = col(report, "label")
        self.assertEqual(label["type"], "string")
        self.assertEqual((label["min"], label["max"]), ("alpha", "beta"))
        self.assertEqual(label["distinct_count"], 2)
        self.assertEqual(report["anomalies"], [])

    def test_columns_in_header_order_with_index(self) -> None:
        report = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_all_empty_column_is_empty_type(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        b = col(report, "b")
        self.assertEqual(b["type"], "empty")
        self.assertEqual(b["null_count"], 2)
        self.assertEqual(b["null_rate"], 1.0)
        self.assertIsNone(b["min"])
        self.assertIsNone(b["max"])
        self.assertEqual(b["distinct_count"], 0)

    def test_string_bounds_and_mixed_numbers_and_text(self) -> None:
        report = profile_csv("v\n10\nabc\n")
        self.assertEqual(col(report, "v")["type"], "string")
        self.assertEqual((col(report, "v")["min"], col(report, "v")["max"]), ("10", "abc"))

    def test_invalid_iso_date_is_string(self) -> None:
        report = profile_csv("d\n2024-02-30\n2024-01-01\n")
        self.assertEqual(col(report, "d")["type"], "string")

    def test_iso_date_bounds_and_drift(self) -> None:
        text = "d\n2024-01-01\n2024-13-01\n2024-06-01\n"
        report = profile_csv(text)
        self.assertEqual(col(report, "d")["type"], "iso_date")
        self.assertEqual(report["anomalies"][0]["kind"], "type_drift")
        self.assertEqual(report["anomalies"][0]["line"], 3)

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "a,b\n1,x\n2,y\n"
        first = profile_csv(text)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(profile_csv(text), sort_keys=True))
        json.dumps(first)

    def test_delimiter_override_and_sniffing(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n", delimiter=";")
        self.assertEqual(report["header"], ["a", "b"])
        self.assertEqual(report["dialect"]["delimiter"], ";")
        sniffed = profile_csv("a|b\n1|2\n3|4\n")
        self.assertEqual(sniffed["dialect"]["delimiter"], "|")

    def test_quoted_fields_and_crlf(self) -> None:
        report = profile_csv('name,n\r\n"Smith, J",1\r\n"x",2\r\n')
        self.assertEqual(col(report, "name")["distinct_count"], 2)
        self.assertEqual(report["dialect"]["lineterminator"], "\r\n")

    def test_null_rate_rounding_and_high_null_threshold(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,5\n")
        self.assertEqual(col(report, "b")["null_rate"], round(2 / 3, 6))


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_with_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = [a for a in report["anomalies"] if a["kind"] == "ragged_row"]
        self.assertEqual([a["line"] for a in ragged], [3, 4])
        self.assertEqual(ragged[0]["detail"], "expected 3 fields, got 2")
        self.assertEqual(ragged[1]["detail"], "expected 3 fields, got 4")
        self.assertEqual(report["row_count"], 3)

    def test_ragged_row_line_number_with_quoted_newline(self) -> None:
        text = 'a,b\n"multi\nline",2\n9\n'
        report = profile_csv(text)
        ragged = [a for a in report["anomalies"] if a["kind"] == "ragged_row"]
        self.assertEqual([a["line"] for a in ragged], [4])

    def test_ragged_short_row_is_not_drift_and_counts_as_null(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n")
        ragged = [a for a in report["anomalies"] if a["kind"] == "ragged_row"]
        self.assertEqual([a["line"] for a in ragged], [3])
        self.assertEqual([a for a in report["anomalies"] if a["kind"] == "type_drift"], [])
        self.assertEqual(col(report, "b")["type"], "int")

    def test_blank_lines_are_skipped(self) -> None:
        report = profile_csv("a,b\n1,2\n\n3,4\n")
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"], [])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,id\n1,a,2,3\n")
        dups = [a for a in report["anomalies"] if a["kind"] == "duplicate_header"]
        self.assertEqual(len(dups), 1)
        self.assertEqual(dups[0]["line"], 1)
        self.assertIn("'id'", dups[0]["detail"])
        self.assertIn("3 times", dups[0]["detail"])

    def test_high_null_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n")
        high = [a for a in report["anomalies"] if a["kind"] == "high_null_column"]
        self.assertEqual(len(high), 1)
        self.assertIn("'b'", high[0]["detail"])
        self.assertEqual(high[0]["line"], 1)

    def test_high_null_threshold_is_configurable(self) -> None:
        text = "a,b\n1,\n2,x\n3,y\n4,z\n"
        self.assertEqual(
            [a for a in profile_csv(text)["anomalies"] if a["kind"] == "high_null_column"],
            [],
        )
        report = profile_csv(text, high_null_rate=0.25)
        high = [a for a in report["anomalies"] if a["kind"] == "high_null_column"]
        self.assertEqual(len(high), 1)

    def test_type_drift_exact_line(self) -> None:
        text = "n\n1\n2\nthree\n4\n"
        report = profile_csv(text)
        self.assertEqual(col(report, "n")["type"], "int")
        drift = [a for a in report["anomalies"] if a["kind"] == "type_drift"]
        self.assertEqual([a["line"] for a in drift], [4])
        self.assertIn("'three'", drift[0]["detail"])
        self.assertEqual((col(report, "n")["min"], col(report, "n")["max"]), (1, 4))
        text2 = "n,m\n1,a\n2,b\nx,c\n4,d\n"
        report2 = profile_csv(text2)
        drift2 = [a for a in report2["anomalies"] if a["kind"] == "type_drift"]
        self.assertEqual([a["line"] for a in drift2], [4])
        self.assertEqual(col(report2, "n")["type"], "int")

    def test_float_column_accepts_ints_and_flags_text(self) -> None:
        report = profile_csv("x\n1.5\n2\nbad\n")
        self.assertEqual(col(report, "x")["type"], "float")
        drift = [a for a in report["anomalies"] if a["kind"] == "type_drift"]
        self.assertEqual([a["line"] for a in drift], [4])
        report2 = profile_csv("x\n1.5\n2\n3\n")
        self.assertEqual(col(report2, "x")["type"], "float")
        self.assertEqual(report2["anomalies"], [])

    def test_anomalies_sorted_by_line(self) -> None:
        text = "a,a\n1,2\n3\n"
        report = profile_csv(text)
        lines = [a["line"] for a in report["anomalies"]]
        self.assertEqual(lines, sorted(lines))


class TestEmptyAndErrors(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["header"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])

    def test_whitespace_only_text(self) -> None:
        self.assertEqual(profile_csv("   \n\n")["columns"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["header"], ["a", "b"])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(col(report, "a")["type"], "empty")
        self.assertEqual(col(report, "a")["null_rate"], 0.0)

    def test_sniff_empty_and_defaults(self) -> None:
        self.assertEqual(
            sniff_dialect(""),
            {"delimiter": ",", "quotechar": '"', "lineterminator": "\n"},
        )

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            sniff_dialect(b"a,b")  # type: ignore[arg-type]

    def test_rejects_bad_delimiter(self) -> None:
        for bad in ("", ",,", 5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv("a,b\n", delimiter=bad)  # type: ignore[arg-type]

    def test_rejects_bad_threshold(self) -> None:
        for bad in (-0.1, 1.5, True, "0.5"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv("a\n1\n", high_null_rate=bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
