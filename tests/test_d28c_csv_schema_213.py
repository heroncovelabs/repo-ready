import unittest

from repo_ready.d28c_csv_schema_213 import (
    ColumnSpec,
    RowError,
    Schema,
    coerce_value,
    validate_csv,
    validate_header,
    validate_rows,
)


def people_schema(allow_extra: bool = False) -> Schema:
    return Schema(
        (
            ColumnSpec("name"),
            ColumnSpec("age", "int"),
            ColumnSpec("score", "float", required=False),
            ColumnSpec("active", "bool", required=False),
        ),
        allow_extra_columns=allow_extra,
    )


def codes(report) -> list[tuple[int, str | None, str]]:
    return [(error.record, error.column, error.code) for error in report.errors]


class TestColumnSpecAndSchema(unittest.TestCase):
    def test_defaults(self) -> None:
        column = ColumnSpec("name")
        self.assertEqual(column.type, "str")
        self.assertTrue(column.required)

    def test_rejects_bad_column_specs(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec(1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ColumnSpec("  ")
        with self.assertRaises(ValueError):
            ColumnSpec(" name")
        with self.assertRaises(ValueError):
            ColumnSpec("name", "date")
        with self.assertRaises(TypeError):
            ColumnSpec("name", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ColumnSpec("name", required=1)  # type: ignore[arg-type]

    def test_rejects_bad_schemas(self) -> None:
        with self.assertRaises(ValueError):
            Schema(())
        with self.assertRaises(TypeError):
            Schema([ColumnSpec("a")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Schema(("a",))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Schema((ColumnSpec("a"), ColumnSpec("a", "int")))
        with self.assertRaises(TypeError):
            Schema((ColumnSpec("a"),), allow_extra_columns="yes")  # type: ignore[arg-type]

    def test_column_lookup(self) -> None:
        schema = people_schema()
        self.assertEqual(schema.column("age"), ColumnSpec("age", "int"))
        self.assertIsNone(schema.column("missing"))


class TestCoerceValue(unittest.TestCase):
    def test_str_is_kept_verbatim(self) -> None:
        self.assertEqual(coerce_value("  hi ", "str"), "  hi ")

    def test_int(self) -> None:
        self.assertEqual(coerce_value(" 42 ", "int"), 42)
        self.assertEqual(coerce_value("-7", "int"), -7)
        self.assertEqual(coerce_value("+0", "int"), 0)
        self.assertEqual(coerce_value("9" * 30, "int"), int("9" * 30))
        for raw in ("4.2", "1e3", "0x10", "1_000", "", "abc"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                coerce_value(raw, "int")

    def test_float(self) -> None:
        self.assertEqual(coerce_value("1.5", "float"), 1.5)
        self.assertEqual(coerce_value("-1e-3", "float"), -0.001)
        self.assertEqual(coerce_value("3", "float"), 3.0)
        for raw in ("nan", "inf", "-Infinity", "1e400", "one", ""):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                coerce_value(raw, "float")

    def test_bool(self) -> None:
        for raw in ("true", "TRUE", "Yes", "1"):
            self.assertIs(coerce_value(raw, "bool"), True)
        for raw in ("false", "No", " 0 "):
            self.assertIs(coerce_value(raw, "bool"), False)
        for raw in ("y", "2", "", "truthy"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                coerce_value(raw, "bool")

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            coerce_value(5, "int")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            coerce_value("5", "decimal")


class TestValidateHeader(unittest.TestCase):
    def test_valid_header_in_any_order(self) -> None:
        self.assertEqual(validate_header(["age", "name"], people_schema()), ())

    def test_reports_problems_in_deterministic_order(self) -> None:
        errors = validate_header(["extra", "name", "", "name"], people_schema())
        self.assertEqual(
            [(error.column, error.code) for error in errors],
            [
                ("extra", "unexpected_column"),
                (None, "empty_column_name"),
                ("name", "duplicate_column"),
                ("age", "missing_column"),
            ],
        )
        self.assertTrue(all(error.record == 1 for error in errors))

    def test_extra_columns_allowed(self) -> None:
        self.assertEqual(validate_header(["name", "age", "notes"], people_schema(allow_extra=True)), ())

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            validate_header("name,age", people_schema())
        with self.assertRaises(TypeError):
            validate_header(["name", 1], people_schema())  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            validate_header(["name"], None)  # type: ignore[arg-type]


class TestValidateCsv(unittest.TestCase):
    def test_happy_path_coerces_values(self) -> None:
        text = "name,age,score,active\r\nAda,36,9.5,yes\r\nBob,7,,\r\n"
        report = validate_csv(text, people_schema())
        self.assertTrue(report.ok)
        self.assertEqual(report.header, ("name", "age", "score", "active"))
        self.assertEqual(
            report.rows,
            (
                {"name": "Ada", "age": 36, "score": 9.5, "active": True},
                {"name": "Bob", "age": 7, "score": None, "active": None},
            ),
        )
        self.assertEqual(report.format_errors(), "")

    def test_optional_columns_may_be_absent(self) -> None:
        report = validate_csv("age,name\n1,a\n", people_schema())
        self.assertTrue(report.ok)
        self.assertEqual(report.rows, ({"name": "a", "age": 1, "score": None, "active": None},))

    def test_header_only(self) -> None:
        report = validate_csv("name,age\n", people_schema())
        self.assertTrue(report.ok)
        self.assertEqual(report.rows, ())

    def test_empty_input(self) -> None:
        for text, code in (("", "empty_input"), ("\nAda,1\n", "empty_header")):
            with self.subTest(text=text):
                report = validate_csv(text, people_schema())
                self.assertFalse(report.ok)
                self.assertEqual(report.header, ())
                self.assertEqual(report.rows, ())
                self.assertEqual(codes(report), [(1, None, code)])

    def test_blank_lines_are_skipped_but_counted(self) -> None:
        report = validate_csv("name,age\n\nAda,x\n", people_schema())
        self.assertEqual(codes(report), [(3, "age", "invalid_int")])

    def test_row_errors_are_ordered_by_record_then_header_position(self) -> None:
        text = "active,name,age\nmaybe,,x\nyes,Ada,1\nno,Bob\n1,Cy,1.5\n"
        report = validate_csv(text, people_schema())
        self.assertEqual(
            codes(report),
            [
                (2, "active", "invalid_bool"),
                (2, "name", "missing_value"),
                (2, "age", "invalid_int"),
                (4, None, "field_count"),
                (5, "age", "invalid_int"),
            ],
        )
        self.assertEqual(report.rows, ({"name": "Ada", "age": 1, "score": None, "active": True},))

    def test_output_is_deterministic(self) -> None:
        text = "name,age\n,x\nAda,\n"
        first = validate_csv(text, people_schema())
        second = validate_csv(text, people_schema())
        self.assertEqual(first, second)
        self.assertEqual(
            first.format_errors(),
            "record 2, column 'name': missing_value: required value is empty\n"
            "record 2, column 'age': invalid_int: expected an integer\n"
            "record 3, column 'age': missing_value: required value is empty",
        )

    def test_whitespace_only_required_value_is_missing(self) -> None:
        report = validate_csv("name,age\n   ,1\n", people_schema())
        self.assertEqual(codes(report), [(2, "name", "missing_value")])

    def test_quoted_fields_with_commas_and_newlines(self) -> None:
        report = validate_csv('name,age\n"Lovelace, Ada\nCountess",36\n', people_schema())
        self.assertTrue(report.ok)
        self.assertEqual(report.rows[0]["name"], "Lovelace, Ada\nCountess")

    def test_malformed_csv_stops_parsing(self) -> None:
        report = validate_csv('name,age\nAda,1\n"Bob,2\n', people_schema())
        self.assertEqual(codes(report), [(3, None, "malformed_record")])
        self.assertEqual(report.rows, ({"name": "Ada", "age": 1, "score": None, "active": None},))

    def test_header_errors_precede_row_errors(self) -> None:
        report = validate_csv("name,bogus\nAda,1\n,2\n", people_schema())
        self.assertEqual(
            codes(report),
            [
                (1, "bogus", "unexpected_column"),
                (1, "age", "missing_column"),
                (3, "name", "missing_value"),
            ],
        )

    def test_messages_do_not_echo_values(self) -> None:
        secret = "hunter2"
        report = validate_csv(f"name,age\nAda,{secret}\n", people_schema())
        self.assertNotIn(secret, report.format_errors())

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            validate_csv(b"name\n", people_schema())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_csv("name\n", "schema")  # type: ignore[arg-type]


class TestValidateRows(unittest.TestCase):
    def test_matches_csv_validation(self) -> None:
        records = [["name", "age"], ["Ada", "36"], ["Bob", "x"]]
        report = validate_rows(records, people_schema())
        self.assertEqual(report, validate_csv("name,age\nAda,36\nBob,x\n", people_schema()))
        self.assertEqual(report.errors, (RowError(3, "age", "invalid_int", "expected an integer"),))

    def test_empty_records(self) -> None:
        report = validate_rows([], people_schema())
        self.assertEqual(codes(report), [(1, None, "empty_input")])

    def test_empty_header_record(self) -> None:
        report = validate_rows([[], ["Ada", "1"]], people_schema())
        self.assertEqual(codes(report), [(1, None, "empty_header")])

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            validate_rows("name,age", people_schema())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_rows([["name"], "Ada"], people_schema())  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            validate_rows([["name"], ["Ada", 1]], people_schema())  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            validate_rows([["name"]], None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
