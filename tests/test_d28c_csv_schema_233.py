import unittest

from repo_ready.d28c_csv_schema_233 import (
    ColumnSpec,
    RowError,
    Schema,
    coerce_value,
    validate_csv,
    validate_header,
)


def make_schema(allow_extra: bool = False) -> Schema:
    return Schema(
        (
            ColumnSpec("id", "int", min_value=1),
            ColumnSpec("name"),
            ColumnSpec("score", "float", nullable=True, min_value=0.0, max_value=100.0),
            ColumnSpec("active", "bool", required=False),
        ),
        allow_extra=allow_extra,
    )


class TestColumnSpec(unittest.TestCase):
    def test_defaults(self) -> None:
        spec = ColumnSpec("x")
        self.assertEqual(spec.type, "str")
        self.assertTrue(spec.required)
        self.assertFalse(spec.nullable)

    def test_invalid_specs(self) -> None:
        cases = [
            ({"name": ""}, ValueError),
            ({"name": 3}, ValueError),
            ({"name": " x"}, ValueError),
            ({"name": "x", "type": "date"}, ValueError),
            ({"name": "x", "required": 1}, TypeError),
            ({"name": "x", "nullable": "no"}, TypeError),
            ({"name": "x", "min_value": 1}, ValueError),
            ({"name": "x", "type": "int", "min_value": True}, TypeError),
            ({"name": "x", "type": "float", "max_value": float("inf")}, TypeError),
            ({"name": "x", "type": "int", "min_value": 5, "max_value": 4}, ValueError),
        ]
        for kwargs, exc in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(exc):
                    ColumnSpec(**kwargs)

    def test_equal_bounds_allowed(self) -> None:
        spec = ColumnSpec("x", "int", min_value=3, max_value=3)
        self.assertEqual(coerce_value("3", spec), 3)


class TestSchema(unittest.TestCase):
    def test_invalid_schemas(self) -> None:
        with self.assertRaises(ValueError):
            Schema(())
        with self.assertRaises(ValueError):
            Schema([ColumnSpec("a")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Schema(("a",))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Schema((ColumnSpec("a"), ColumnSpec("a", "int")))
        with self.assertRaises(TypeError):
            Schema((ColumnSpec("a"),), allow_extra=1)  # type: ignore[arg-type]

    def test_column_lookup(self) -> None:
        schema = make_schema()
        self.assertEqual(schema.column("id"), ColumnSpec("id", "int", min_value=1))
        self.assertIsNone(schema.column("missing"))


class TestCoerceValue(unittest.TestCase):
    def test_str_is_verbatim(self) -> None:
        self.assertEqual(coerce_value(" a b ", ColumnSpec("x")), " a b ")

    def test_int(self) -> None:
        spec = ColumnSpec("x", "int")
        self.assertEqual(coerce_value(" 42 ", spec), 42)
        self.assertEqual(coerce_value("-7", spec), -7)
        self.assertEqual(coerce_value("+0", spec), 0)
        for bad in ("1.0", "1_000", "abc", chr(0x0661), "0x1"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "invalid int"):
                    coerce_value(bad, spec)

    def test_float(self) -> None:
        spec = ColumnSpec("x", "float")
        self.assertEqual(coerce_value("1.5", spec), 1.5)
        self.assertEqual(coerce_value("2", spec), 2.0)
        self.assertEqual(coerce_value(".5", spec), 0.5)
        self.assertEqual(coerce_value("1e3", spec), 1000.0)
        for bad in ("nan", "inf", "1,5", "e3", "."):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "invalid float"):
                    coerce_value(bad, spec)
        with self.assertRaisesRegex(ValueError, "out of range"):
            coerce_value("1e999", spec)

    def test_bool(self) -> None:
        spec = ColumnSpec("x", "bool")
        for raw in ("true", "TRUE", "Yes", "1"):
            self.assertIs(coerce_value(raw, spec), True)
        for raw in ("false", "No", "0"):
            self.assertIs(coerce_value(raw, spec), False)
        with self.assertRaisesRegex(ValueError, "invalid bool"):
            coerce_value("y", spec)

    def test_empty_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "value is required"):
            coerce_value("", ColumnSpec("x"))
        with self.assertRaisesRegex(ValueError, "value is required"):
            coerce_value("  ", ColumnSpec("x", "int"))
        self.assertIsNone(coerce_value("", ColumnSpec("x", "int", nullable=True)))
        self.assertIsNone(coerce_value(" ", ColumnSpec("x", nullable=True)))

    def test_bounds_are_inclusive(self) -> None:
        spec = ColumnSpec("x", "int", min_value=0, max_value=10)
        self.assertEqual(coerce_value("0", spec), 0)
        self.assertEqual(coerce_value("10", spec), 10)
        with self.assertRaisesRegex(ValueError, "below minimum 0"):
            coerce_value("-1", spec)
        with self.assertRaisesRegex(ValueError, "above maximum 10"):
            coerce_value("11", spec)

    def test_type_errors(self) -> None:
        with self.assertRaises(TypeError):
            coerce_value(1, ColumnSpec("x"))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            coerce_value("1", "int")  # type: ignore[arg-type]


class TestValidateHeader(unittest.TestCase):
    def test_valid_header(self) -> None:
        self.assertEqual(validate_header(["name", "id", "score"], make_schema()), ())

    def test_problems_in_fixed_order(self) -> None:
        problems = validate_header(["zeta", "", "name", "name", "extra"], make_schema())
        self.assertEqual(
            problems,
            (
                "column 2 has a blank name",
                "duplicate column 'name'",
                "missing required column 'id'",
                "missing required column 'score'",
                "unexpected column 'zeta'",
                "unexpected column 'extra'",
            ),
        )

    def test_repeated_duplicate_reported_once(self) -> None:
        problems = validate_header(["id", "name", "score", "id", "id"], make_schema())
        self.assertEqual(problems, ("duplicate column 'id'",))

    def test_allow_extra(self) -> None:
        header = ["id", "name", "score", "notes"]
        self.assertEqual(validate_header(header, make_schema(allow_extra=True)), ())

    def test_type_errors(self) -> None:
        with self.assertRaises(TypeError):
            validate_header("id,name", make_schema())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_header(["id", 2], make_schema())  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            validate_header(["id"], None)  # type: ignore[arg-type]


class TestValidateCsv(unittest.TestCase):
    def test_happy_path(self) -> None:
        text = "id,name,score,active\r\n1,Ada,99.5,yes\r\n2,Bob,,no\r\n"
        report = validate_csv(text, make_schema())
        self.assertTrue(report.ok)
        self.assertEqual(report.header, ("id", "name", "score", "active"))
        self.assertEqual(
            report.rows,
            (
                {"id": 1, "name": "Ada", "score": 99.5, "active": True},
                {"id": 2, "name": "Bob", "score": None, "active": False},
            ),
        )
        self.assertEqual(list(report.rows[0]), ["id", "name", "score", "active"])

    def test_optional_column_absent_and_reordered_header(self) -> None:
        report = validate_csv("score,name,id\n0,Ada,1\n", make_schema())
        self.assertEqual(report.rows, ({"id": 1, "name": "Ada", "score": 0.0, "active": None},))

    def test_extra_columns_dropped_when_allowed(self) -> None:
        report = validate_csv("id,name,score,notes\n1,Ada,1,hi\n", make_schema(allow_extra=True))
        self.assertTrue(report.ok)
        self.assertEqual(report.rows, ({"id": 1, "name": "Ada", "score": 1.0, "active": None},))

    def test_empty_input(self) -> None:
        for text in ("", "\n"):
            with self.subTest(text=text):
                report = validate_csv(text, make_schema())
                self.assertFalse(report.ok)
                self.assertEqual(report.header_errors, ("missing header row",))
                self.assertEqual(report.rows, ())

    def test_header_only(self) -> None:
        report = validate_csv("id,name,score\n", make_schema())
        self.assertTrue(report.ok)
        self.assertEqual(report.rows, ())
        self.assertEqual(report.errors, ())

    def test_bom_is_stripped(self) -> None:
        report = validate_csv(chr(0xFEFF) + "id,name,score\n1,Ada,2\n", make_schema())
        self.assertTrue(report.ok)
        self.assertEqual(report.header[0], "id")

    def test_header_errors_stop_row_processing(self) -> None:
        report = validate_csv("id,name\nx,y\n", make_schema())
        self.assertEqual(report.header_errors, ("missing required column 'score'",))
        self.assertEqual(report.errors, ())
        self.assertEqual(report.rows, ())

    def test_row_errors_are_deterministic(self) -> None:
        text = (
            "id,name,score\n"
            "0,Ada,101\n"  # row 2: id below min, score above max
            "2,Bob\n"  # row 3: wrong field count
            "\n"  # row 4: blank, skipped
            "3,,abc\n"  # row 5: empty name, bad float
            "4,Cy,50\n"  # row 6: valid
        )
        report = validate_csv(text, make_schema())
        self.assertFalse(report.ok)
        self.assertEqual(report.rows, ({"id": 4, "name": "Cy", "score": 50.0, "active": None},))
        self.assertEqual(
            [str(error) for error in report.errors],
            [
                "row 2, column 'id': 0 is below minimum 1",
                "row 2, column 'score': 101.0 is above maximum 100.0",
                "row 3: expected 3 fields, got 2",
                "row 5, column 'name': value is required",
                "row 5, column 'score': invalid float 'abc'",
            ],
        )
        self.assertEqual(report.errors, validate_csv(text, make_schema()).errors)

    def test_row_error_fields(self) -> None:
        report = validate_csv("name,id,score\nAda,x,1\n", make_schema())
        self.assertEqual(report.errors, (RowError(2, 2, "id", "invalid int 'x'"),))
        self.assertEqual(report.errors[0].column, "id")

    def test_row_error_ordering(self) -> None:
        errors = [RowError(3, 1, "a", "m"), RowError(2, 2, "b", "m"), RowError(2, 0, None, "m")]
        self.assertEqual([(e.row, e.position) for e in sorted(errors)], [(2, 0), (2, 2), (3, 1)])

    def test_quoted_fields(self) -> None:
        text = 'id,name,score\n1,"Smith, Jo",2\n2,"line\nbreak",3\n'
        report = validate_csv(text, make_schema())
        self.assertTrue(report.ok)
        self.assertEqual([row["name"] for row in report.rows], ["Smith, Jo", "line\nbreak"])

    def test_malformed_quoting(self) -> None:
        report = validate_csv('id,name,score\n1,"Ada"x,2\n3,Bo,4\n', make_schema())
        self.assertEqual(len(report.errors), 1)
        self.assertEqual(report.errors[0].row, 2)
        self.assertIsNone(report.errors[0].column)
        self.assertTrue(report.errors[0].message.startswith("malformed record"))
        self.assertEqual(report.rows, ())

    def test_malformed_header(self) -> None:
        report = validate_csv('"id"x,name\n', make_schema())
        self.assertEqual(len(report.header_errors), 1)
        self.assertTrue(report.header_errors[0].startswith("malformed header row"))

    def test_custom_delimiter(self) -> None:
        report = validate_csv("id;name;score\n1;Ada;2\n", make_schema(), delimiter=";")
        self.assertTrue(report.ok)
        self.assertEqual(report.rows[0]["name"], "Ada")

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            validate_csv(b"id\n", make_schema())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_csv("id\n", {"id": "int"})  # type: ignore[arg-type]
        for delimiter in ("", ";;", '"', "\n"):
            with self.subTest(delimiter=delimiter):
                with self.assertRaises(ValueError):
                    validate_csv("id\n", make_schema(), delimiter=delimiter)


if __name__ == "__main__":
    unittest.main()
