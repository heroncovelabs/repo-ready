import json
import unittest

from repo_ready.csv_profiler_d24e1_133 import (
    Anomaly,
    profile_csv,
    profile_to_dict,
    sniff_dialect,
)


def column(profile, name):
    (found,) = [c for c in profile.columns if c.name == name]
    return found


class TestProfileTypes(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = (
            "id,price,active,created,label\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2.25,FALSE,2024-03-10,beta\n"
            "3,10,true,2023-12-31,alpha\n"
        )
        profile = profile_csv(text)
        self.assertEqual(profile.row_count, 3)
        self.assertEqual(
            [c.name for c in profile.columns], ["id", "price", "active", "created", "label"]
        )
        self.assertEqual(
            [c.type for c in profile.columns],
            ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual((column(profile, "id").min_value, column(profile, "id").max_value), ("1", "3"))
        self.assertEqual(
            (column(profile, "price").min_value, column(profile, "price").max_value), ("1.5", "10")
        )
        self.assertEqual(
            (column(profile, "active").min_value, column(profile, "active").max_value),
            ("FALSE", "true"),
        )
        self.assertEqual(
            (column(profile, "created").min_value, column(profile, "created").max_value),
            ("2023-12-31", "2024-03-10"),
        )
        self.assertEqual(column(profile, "label").distinct_count, 2)
        self.assertEqual(profile.anomalies, ())

    def test_null_rates_and_counts(self) -> None:
        text = "a,b\n1,\n2,x\n,  \n4,y\n"
        profile = profile_csv(text)
        a = column(profile, "a")
        self.assertEqual((a.count, a.null_count, a.null_rate), (3, 1, 0.25))
        self.assertEqual(a.type, "int")
        b = column(profile, "b")
        self.assertEqual((b.count, b.null_count, b.null_rate), (2, 2, 0.5))
        self.assertEqual(b.type, "string")
        self.assertEqual(profile.anomalies, ())

    def test_header_only_input_has_no_rows(self) -> None:
        profile = profile_csv("a,b\n")
        self.assertEqual(profile.row_count, 0)
        self.assertEqual(profile.anomalies, ())
        for c in profile.columns:
            self.assertEqual((c.type, c.count, c.null_count, c.null_rate), ("string", 0, 0, 0.0))
            self.assertIsNone(c.min_value)
            self.assertIsNone(c.max_value)

    def test_all_null_column_has_no_bounds(self) -> None:
        profile = profile_csv("a,b\n1,\n2,\n")
        b = column(profile, "b")
        self.assertEqual((b.type, b.count, b.null_count), ("string", 0, 2))
        self.assertIsNone(b.min_value)
        self.assertIsNone(b.max_value)
        self.assertEqual(b.distinct_count, 0)

    def test_float_and_int_distinction(self) -> None:
        self.assertEqual(column(profile_csv("x\n1\n2\n"), "x").type, "int")
        self.assertEqual(column(profile_csv("x\n1\n2.0\n"), "x").type, "float")
        self.assertEqual(column(profile_csv("x\n-1.5e3\n"), "x").type, "float")

    def test_bool_only_accepts_true_false_words(self) -> None:
        self.assertEqual(column(profile_csv("x\ntrue\nFalse\n"), "x").type, "bool")
        self.assertEqual(column(profile_csv("x\n1\n0\n"), "x").type, "int")


class TestIsoDates(unittest.TestCase):
    def test_iso_date_column(self) -> None:
        profile = profile_csv("d\n2024-02-29\n2023-01-01\n")
        d = column(profile, "d")
        self.assertEqual(d.type, "iso_date")
        self.assertEqual((d.min_value, d.max_value), ("2023-01-01", "2024-02-29"))

    def test_invalid_calendar_date_is_string(self) -> None:
        self.assertEqual(column(profile_csv("d\n2023-02-30\n2023-01-01\n"), "d").type, "string")

    def test_non_iso_date_format_is_string(self) -> None:
        self.assertEqual(column(profile_csv("d\n01/02/2024\n2024-01-01\n"), "d").type, "string")


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_have_exact_line_numbers(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        profile = profile_csv(text)
        ragged = [a for a in profile.anomalies if a.kind == "ragged_row"]
        self.assertEqual([a.line for a in ragged], [3, 4])
        self.assertEqual(ragged[0].column, None)
        self.assertEqual(ragged[0].detail, "expected 3 fields, got 2")

    def test_blank_lines_are_not_ragged_and_keep_line_numbers(self) -> None:
        text = "a,b\n1,2\n\n3\n"
        profile = profile_csv(text)
        ragged = [a for a in profile.anomalies if a.kind == "ragged_row"]
        self.assertEqual([a.line for a in ragged], [4])
        self.assertEqual(profile.row_count, 2)

    def test_duplicate_headers(self) -> None:
        profile = profile_csv("id,name,id\n1,a,2\n")
        dup = [a for a in profile.anomalies if a.kind == "duplicate_header"]
        self.assertEqual(dup, [Anomaly(kind="duplicate_header", line=1, column="id", detail="header name 'id' appears 2 times")])
        self.assertEqual([c.name for c in profile.columns], ["id", "name", "id"])

    def test_high_null_column(self) -> None:
        profile = profile_csv("a,b\n1,\n2,\n3,z\n")
        high = [a for a in profile.anomalies if a.kind == "high_null"]
        self.assertEqual([(a.column, a.line) for a in high], [("b", 1)])

    def test_exactly_half_null_is_not_high(self) -> None:
        profile = profile_csv("a\n1\n\n")
        self.assertEqual([a for a in profile.anomalies if a.kind == "high_null"], [])

    def test_type_drift_reports_exact_line(self) -> None:
        text = "n\n1\n2\n3\n4\n5\n6\n7\n8\n9\n10\nabc\n"
        profile = profile_csv(text)
        self.assertEqual(column(profile, "n").type, "int")
        drift = [a for a in profile.anomalies if a.kind == "type_drift"]
        self.assertEqual(len(drift), 1)
        self.assertEqual((drift[0].line, drift[0].column), (12, "n"))
        self.assertEqual(drift[0].detail, "value 'abc' does not fit type int")

    def test_quoted_multiline_record_starts_at_its_line(self) -> None:
        text = 'a,b\n"x\ny",1\n2\n'
        profile = profile_csv(text)
        ragged = [a for a in profile.anomalies if a.kind == "ragged_row"]
        self.assertEqual([a.line for a in ragged], [4])


class TestDialectAndErrors(unittest.TestCase):
    def test_semicolon_dialect_is_sniffed(self) -> None:
        profile = profile_csv("a;b;c\n1;2;3\n4;5;6\n7;8;9\n")
        self.assertEqual(profile.dialect.delimiter, ";")
        self.assertEqual(profile.dialect.lineterminator, "\n")
        self.assertEqual([c.type for c in profile.columns], ["int", "int", "int"])

    def test_crlf_terminator_detected(self) -> None:
        self.assertEqual(sniff_dialect("a,b\r\n1,2\r\n").lineterminator, "\r\n")

    def test_empty_text_raises(self) -> None:
        for bad in ("", "   \n  "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv(bad)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(None)  # type: ignore[arg-type]

    def test_profile_to_dict_rejects_other_types(self) -> None:
        with self.assertRaises(TypeError):
            profile_to_dict({"columns": []})  # type: ignore[arg-type]


class TestSerialisation(unittest.TestCase):
    def test_dict_is_json_serialisable_and_ordered(self) -> None:
        profile = profile_csv("b,a\n2,x\n1,y\n3,x\n")
        data = profile_to_dict(profile)
        self.assertEqual(json.loads(json.dumps(data)), data)
        self.assertEqual([c["name"] for c in data["columns"]], ["b", "a"])
        self.assertEqual([c["index"] for c in data["columns"]], [0, 1])
        self.assertEqual(data["columns"][0]["min"], "1")
        self.assertEqual(data["columns"][0]["max"], "3")
        self.assertEqual(data["columns"][1]["distinct_count"], 2)
        self.assertEqual(data["anomalies"], [])

    def test_repeated_profiles_are_identical(self) -> None:
        text = "a,b\n1,x\n2,\nbad,y\n"
        self.assertEqual(
            profile_to_dict(profile_csv(text)), profile_to_dict(profile_csv(text))
        )


if __name__ == "__main__":
    unittest.main()
