import csv
import unittest
from types import MappingProxyType

from repo_ready.d28c_csv_schema_113 import (
    BOOL_FALSE_VALUES,
    BOOL_TRUE_VALUES,
    SUPPORTED_TYPES,
    ColumnSpec,
    CsvSchema,
    CsvValidationResult,
    RowError,
    ValidRow,
    check_header,
    coerce_value,
    validate_csv,
)

SCHEMA = CsvSchema(
    columns=(
        ColumnSpec("id", "int"),
        ColumnSpec("name"),
        ColumnSpec("score", "float"),
        ColumnSpec("active", "bool"),
        ColumnSpec("note", "str", required=False),
    )
)


class TestColumnSpec(unittest.TestCase):
    def test_defaults(self) -> None:
        spec = ColumnSpec("title")
        self.assertEqual(spec.type, "str")
        self.assertTrue(spec.required)

    def test_rejects_non_str_name(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec(42)  # type: ignore[arg-type]

    def test_rejects_list_name_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec(["id"])  # type: ignore[arg-type]

    def test_rejects_empty_name(self) -> None:
        with self.assertRaises(ValueError):
            ColumnSpec("")

    def test_rejects_padded_name(self) -> None:
        with self.assertRaises(ValueError):
            ColumnSpec(" id")

    def test_rejects_control_character_in_name(self) -> None:
        with self.assertRaises(ValueError):
            ColumnSpec("a\nb")

    def test_rejects_unknown_type(self) -> None:
        with self.assertRaises(ValueError):
            ColumnSpec("id", "decimal")

    def test_rejects_non_str_type(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec("id", 1)  # type: ignore[arg-type]

    def test_rejects_non_bool_required(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec("id", "int", required=1)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        spec = ColumnSpec("id")
        with self.assertRaises(AttributeError):
            spec.name = "other"  # type: ignore[misc]


class TestCsvSchema(unittest.TestCase):
    def test_accepts_list_and_stores_tuple(self) -> None:
        schema = CsvSchema(columns=[ColumnSpec("a")])  # type: ignore[arg-type]
        self.assertIsInstance(schema.columns, tuple)

    def test_rejects_empty_columns(self) -> None:
        with self.assertRaises(ValueError):
            CsvSchema(columns=())

    def test_rejects_non_sequence_columns(self) -> None:
        with self.assertRaises(TypeError):
            CsvSchema(columns="abc")  # type: ignore[arg-type]

    def test_rejects_non_spec_entries(self) -> None:
        with self.assertRaises(TypeError):
            CsvSchema(columns=(ColumnSpec("a"), "b"))  # type: ignore[arg-type]

    def test_rejects_duplicate_names(self) -> None:
        with self.assertRaises(ValueError):
            CsvSchema(columns=(ColumnSpec("a"), ColumnSpec("a", "int")))

    def test_rejects_non_bool_allow_extra(self) -> None:
        with self.assertRaises(TypeError):
            CsvSchema(columns=(ColumnSpec("a"),), allow_extra_columns=0)  # type: ignore[arg-type]


class TestCoerceValue(unittest.TestCase):
    def test_str_is_returned_unchanged(self) -> None:
        self.assertEqual(coerce_value("  padded ", "str"), "  padded ")

    def test_int_happy_path_and_sign(self) -> None:
        self.assertEqual(coerce_value("42", "int"), 42)
        self.assertEqual(coerce_value("-7", "int"), -7)
        self.assertEqual(coerce_value("+3", "int"), 3)
        self.assertEqual(coerce_value(" 5 ", "int"), 5)

    def test_int_boundary_zero(self) -> None:
        self.assertEqual(coerce_value("0", "int"), 0)
        self.assertEqual(coerce_value("-0", "int"), 0)

    def test_int_rejects_bad_text(self) -> None:
        for raw in ("", "1.5", "1_000", "0x10", "1e3", "abc", "--1", " "):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    coerce_value(raw, "int")

    def test_int_rejects_huge_digit_string_as_value_error(self) -> None:
        with self.assertRaises(ValueError):
            coerce_value("9" * 5000, "int")

    def test_float_happy_path(self) -> None:
        self.assertEqual(coerce_value("1.5", "float"), 1.5)
        self.assertEqual(coerce_value("-0.25", "float"), -0.25)
        self.assertEqual(coerce_value("2", "float"), 2.0)
        self.assertEqual(coerce_value("1e3", "float"), 1000.0)
        self.assertEqual(coerce_value(".5", "float"), 0.5)
        self.assertEqual(coerce_value("5.", "float"), 5.0)

    def test_float_rejects_non_finite_and_bad_text(self) -> None:
        for raw in ("nan", "inf", "-Infinity", "1e999", "abc", "", "1,5", "0x1p3"):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    coerce_value(raw, "float")

    def test_float_rejects_very_long_integer_text(self) -> None:
        with self.assertRaises(ValueError):
            coerce_value("1" + "0" * 400 + ".0", "float")

    def test_bool_truthy_and_falsy_words(self) -> None:
        for raw in ("true", "YES", " 1 ", "True"):
            with self.subTest(raw=raw):
                self.assertIs(coerce_value(raw, "bool"), True)
        for raw in ("false", "No", "0", " FALSE "):
            with self.subTest(raw=raw):
                self.assertIs(coerce_value(raw, "bool"), False)

    def test_bool_vocabulary_is_exposed(self) -> None:
        self.assertEqual(BOOL_TRUE_VALUES, frozenset({"true", "yes", "1"}))
        self.assertEqual(BOOL_FALSE_VALUES, frozenset({"false", "no", "0"}))

    def test_bool_rejects_other_words(self) -> None:
        for raw in ("maybe", "2", "on", "t", ""):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    coerce_value(raw, "bool")

    def test_rejects_non_str_raw_value(self) -> None:
        for raw in (1, None, ["1"], b"1"):
            with self.subTest(raw=raw):
                with self.assertRaises(TypeError):
                    coerce_value(raw, "int")  # type: ignore[arg-type]

    def test_rejects_non_str_column_type_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            coerce_value("1", ["int"])  # type: ignore[arg-type]

    def test_rejects_unknown_column_type(self) -> None:
        with self.assertRaises(ValueError):
            coerce_value("1", "decimal")

    def test_supported_types_constant(self) -> None:
        self.assertEqual(SUPPORTED_TYPES, ("str", "int", "float", "bool"))


class TestCheckHeader(unittest.TestCase):
    def test_valid_header_has_no_errors(self) -> None:
        self.assertEqual(
            check_header(["id", "name", "score", "active"], SCHEMA), ()
        )

    def test_optional_column_may_be_absent(self) -> None:
        self.assertEqual(check_header(["id", "name", "score", "active"], SCHEMA), ())

    def test_reports_missing_required_column(self) -> None:
        errors = check_header(["id", "score", "active"], SCHEMA)
        self.assertEqual(
            errors,
            (RowError(1, "name", "required column missing from header"),),
        )

    def test_reports_unexpected_column(self) -> None:
        errors = check_header(["id", "name", "score", "active", "extra"], SCHEMA)
        self.assertEqual(errors, (RowError(1, "extra", "unexpected column in header"),))

    def test_extra_columns_allowed_when_configured(self) -> None:
        schema = CsvSchema(columns=(ColumnSpec("a"),), allow_extra_columns=True)
        self.assertEqual(check_header(["a", "zzz"], schema), ())

    def test_reports_duplicate_header_cell(self) -> None:
        errors = check_header(["id", "name", "name", "score", "active"], SCHEMA)
        self.assertEqual(errors, (RowError(1, "name", "duplicate header column"),))

    def test_reports_empty_header(self) -> None:
        errors = check_header([], SCHEMA)
        self.assertEqual(errors, (RowError(1, None, "header row is empty"),))

    def test_error_order_is_deterministic(self) -> None:
        errors = check_header(["zeta", "alpha"], SCHEMA)
        self.assertEqual([err.column for err in errors], sorted(err.column or "" for err in errors))

    def test_rejects_non_sequence_header(self) -> None:
        with self.assertRaises(TypeError):
            check_header("id,name", SCHEMA)  # type: ignore[arg-type]

    def test_rejects_non_str_header_cell(self) -> None:
        with self.assertRaises(TypeError):
            check_header(["id", ["name"]], SCHEMA)  # type: ignore[list-item]

    def test_rejects_non_schema(self) -> None:
        with self.assertRaises(TypeError):
            check_header(["id"], ["id"])  # type: ignore[arg-type]


class TestValidateCsvHappyPath(unittest.TestCase):
    def test_valid_document(self) -> None:
        text = "id,name,score,active,note\n1,Ann,2.5,yes,hi\n2,Bob,3,no,\n"
        result = validate_csv(text, SCHEMA)
        self.assertIsInstance(result, CsvValidationResult)
        self.assertTrue(result.ok)
        self.assertEqual(result.header, ("id", "name", "score", "active", "note"))
        self.assertEqual(result.errors, ())
        self.assertEqual(
            [dict(row.values) for row in result.rows],
            [
                {"id": 1, "name": "Ann", "score": 2.5, "active": True, "note": "hi"},
                {"id": 2, "name": "Bob", "score": 3.0, "active": False, "note": None},
            ],
        )

    def test_rows_keep_file_order_and_line_numbers(self) -> None:
        text = "id,name,score,active\n3,c,1,true\n1,a,1,true\n2,b,1,true\n"
        result = validate_csv(text, SCHEMA)
        self.assertEqual([row.line for row in result.rows], [2, 3, 4])
        self.assertEqual([row.values["id"] for row in result.rows], [3, 1, 2])

    def test_row_values_are_read_only(self) -> None:
        result = validate_csv("id,name,score,active\n1,a,1,true\n", SCHEMA)
        row = result.rows[0]
        self.assertIsInstance(row, ValidRow)
        self.assertIsInstance(row.values, MappingProxyType)
        with self.assertRaises(TypeError):
            row.values["id"] = 2  # type: ignore[index]

    def test_blank_lines_are_skipped(self) -> None:
        text = "id,name,score,active\n\n1,a,1,true\n\n"
        result = validate_csv(text, SCHEMA)
        self.assertTrue(result.ok)
        self.assertEqual([row.line for row in result.rows], [3])

    def test_extra_columns_are_ignored_in_values_when_allowed(self) -> None:
        schema = CsvSchema(columns=(ColumnSpec("a", "int"),), allow_extra_columns=True)
        result = validate_csv("a,zzz\n1,anything\n", schema)
        self.assertTrue(result.ok)
        self.assertEqual(dict(result.rows[0].values), {"a": 1})

    def test_custom_delimiter(self) -> None:
        result = validate_csv("a;b\n1;x\n", CsvSchema(columns=(ColumnSpec("a", "int"), ColumnSpec("b"))), delimiter=";")
        self.assertTrue(result.ok)
        self.assertEqual(dict(result.rows[0].values), {"a": 1, "b": "x"})

    def test_quoted_field_with_delimiter_and_newline(self) -> None:
        schema = CsvSchema(columns=(ColumnSpec("a"), ColumnSpec("b")))
        result = validate_csv('a,b\n"x,y","line1\nline2"\n', schema)
        self.assertTrue(result.ok)
        self.assertEqual(dict(result.rows[0].values), {"a": "x,y", "b": "line1\nline2"})

    def test_str_values_are_not_stripped(self) -> None:
        schema = CsvSchema(columns=(ColumnSpec("a"),))
        result = validate_csv('a\n" padded "\n', schema)
        self.assertEqual(result.rows[0].values["a"], " padded ")

    def test_header_only_document_has_no_rows(self) -> None:
        result = validate_csv("id,name,score,active\n", SCHEMA)
        self.assertTrue(result.ok)
        self.assertEqual(result.rows, ())


class TestValidateCsvRowErrors(unittest.TestCase):
    def test_wrong_field_count_is_reported_for_the_record(self) -> None:
        text = "id,name,score,active\n1,a,1\n1,a,1,true,extra\n"
        result = validate_csv(text, SCHEMA)
        self.assertEqual(
            result.errors,
            (
                RowError(2, None, "expected 4 fields, got 3"),
                RowError(3, None, "expected 4 fields, got 5"),
            ),
        )
        self.assertEqual(result.rows, ())

    def test_empty_required_cell(self) -> None:
        result = validate_csv("id,name,score,active\n1,,1,true\n", SCHEMA)
        self.assertEqual(result.errors, (RowError(2, "name", "required value is empty"),))

    def test_bad_int_is_reported_with_column(self) -> None:
        result = validate_csv("id,name,score,active\nx,a,1,true\n", SCHEMA)
        self.assertEqual(len(result.errors), 1)
        self.assertEqual(result.errors[0].line, 2)
        self.assertEqual(result.errors[0].column, "id")
        self.assertIn("not an integer", result.errors[0].message)

    def test_bad_float_bad_bool_both_reported_in_column_order(self) -> None:
        result = validate_csv("id,name,score,active\n1,a,nan,maybe\n", SCHEMA)
        self.assertEqual([err.column for err in result.errors], ["score", "active"])

    def test_invalid_row_is_excluded_but_valid_rows_remain(self) -> None:
        text = "id,name,score,active\n1,a,1,true\nbad,b,1,true\n3,c,1,false\n"
        result = validate_csv(text, SCHEMA)
        self.assertFalse(result.ok)
        self.assertEqual([row.line for row in result.rows], [2, 4])
        self.assertEqual([err.line for err in result.errors], [3])

    def test_errors_sorted_by_line_then_column_position(self) -> None:
        text = "id,name,score,active\n1,,nan,true\nx,a,1,maybe\n"
        result = validate_csv(text, SCHEMA)
        self.assertEqual(
            [(err.line, err.column) for err in result.errors],
            [(2, "name"), (2, "score"), (3, "id"), (3, "active")],
        )

    def test_error_output_is_deterministic(self) -> None:
        text = "id,name,score,active\nx,,nan,maybe\n"
        self.assertEqual(validate_csv(text, SCHEMA), validate_csv(text, SCHEMA))

    def test_multiline_record_reports_end_line(self) -> None:
        schema = CsvSchema(columns=(ColumnSpec("a"), ColumnSpec("b", "int")))
        result = validate_csv('a,b\n"x\ny",zz\n', schema)
        self.assertEqual(result.errors, (RowError(3, "b", "not an integer: 'zz'"),))


class TestValidateCsvHeaderErrors(unittest.TestCase):
    def test_missing_required_column_returns_only_header_errors(self) -> None:
        result = validate_csv("id,score,active\n1,1,true\nbad,1,true\n", SCHEMA)
        self.assertEqual(result.rows, ())
        self.assertEqual(
            result.errors,
            (RowError(1, "name", "required column missing from header"),),
        )
        self.assertEqual(result.header, ("id", "score", "active"))

    def test_unexpected_header_column(self) -> None:
        result = validate_csv("id,name,score,active,zzz\n", SCHEMA)
        self.assertEqual(result.errors, (RowError(1, "zzz", "unexpected column in header"),))

    def test_duplicate_header_column(self) -> None:
        result = validate_csv("id,id,name,score,active\n", SCHEMA)
        self.assertEqual(result.errors, (RowError(1, "id", "duplicate header column"),))

    def test_empty_document(self) -> None:
        result = validate_csv("", SCHEMA)
        self.assertFalse(result.ok)
        self.assertEqual(result.header, ())
        self.assertEqual(result.errors, (RowError(1, None, "header row is empty"),))

    def test_only_blank_lines(self) -> None:
        result = validate_csv("\n\n", SCHEMA)
        self.assertEqual(result.errors, (RowError(1, None, "header row is empty"),))

    def test_header_error_hides_row_errors(self) -> None:
        result = validate_csv("id,name,score,active,zzz\nx,a,nan,maybe,1\n", SCHEMA)
        self.assertEqual(len(result.errors), 1)
        self.assertEqual(result.rows, ())


class TestValidateCsvMalformedInput(unittest.TestCase):
    def test_unterminated_quote_is_reported_and_stops_parsing(self) -> None:
        text = 'id,name,score,active\n1,a,1,true\n2,"oops,1,true\n3,c,1,true\n'
        result = validate_csv(text, SCHEMA)
        self.assertEqual([row.line for row in result.rows], [2])
        self.assertEqual(len(result.errors), 1)
        self.assertIsNone(result.errors[0].column)
        self.assertTrue(result.errors[0].message.startswith("malformed CSV"))

    def test_malformed_csv_in_header_also_reports_header_problems(self) -> None:
        result = validate_csv('id,"name\n', SCHEMA)
        self.assertFalse(result.ok)
        self.assertTrue(any(err.message.startswith("malformed CSV") for err in result.errors))

    def test_malformed_csv_after_invalid_header_keeps_both_errors(self) -> None:
        text = 'id,zzz,name,score,active\n1,"x,1,true\n'
        result = validate_csv(text, SCHEMA)
        messages = [err.message for err in result.errors]
        self.assertIn("unexpected column in header", messages)
        self.assertTrue(any(m.startswith("malformed CSV") for m in messages))

    def test_field_size_limit_is_reported(self) -> None:
        big = "x" * (csv.field_size_limit() + 1)
        result = validate_csv(f"a\n{big}\n", CsvSchema(columns=(ColumnSpec("a"),)))
        self.assertFalse(result.ok)
        self.assertTrue(result.errors[0].message.startswith("malformed CSV"))


class TestValidateCsvArgumentErrors(unittest.TestCase):
    def test_text_must_be_str(self) -> None:
        for text in (None, b"id", ["id"], 1):
            with self.subTest(text=text):
                with self.assertRaises(TypeError):
                    validate_csv(text, SCHEMA)  # type: ignore[arg-type]

    def test_schema_must_be_csv_schema(self) -> None:
        with self.assertRaises(TypeError):
            validate_csv("a\n1\n", [ColumnSpec("a")])  # type: ignore[arg-type]

    def test_delimiter_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            validate_csv("a\n", CsvSchema(columns=(ColumnSpec("a"),)), delimiter=None)  # type: ignore[arg-type]

    def test_delimiter_must_be_single_character(self) -> None:
        for delimiter in ("", "::", "\t\t"):
            with self.subTest(delimiter=delimiter):
                with self.assertRaises(ValueError):
                    validate_csv("a\n", CsvSchema(columns=(ColumnSpec("a"),)), delimiter=delimiter)

    def test_delimiter_must_not_be_line_break_or_quote(self) -> None:
        for delimiter in ("\n", "\r", '"'):
            with self.subTest(delimiter=delimiter):
                with self.assertRaises(ValueError):
                    validate_csv("a\n", CsvSchema(columns=(ColumnSpec("a"),)), delimiter=delimiter)


if __name__ == "__main__":
    unittest.main()
