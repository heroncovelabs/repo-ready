import unittest

from repo_ready.d28c_csv_schema_243 import (
    Column,
    coerce_value,
    validate_csv,
    validate_schema,
)

COLS = [Column("id", "int"), Column("name"), Column("score", "float", False)]


class CsvSchemaTests(unittest.TestCase):
    def test_happy(self):
        r = validate_csv(["id", "name", "score"], [["1", "a", "2.5"], ["2", "b", ""]], COLS)
        self.assertTrue(r.ok)
        self.assertEqual(r.rows[0], {"id": 1, "name": "a", "score": 2.5})
        self.assertIsNone(r.rows[1]["score"])

    def test_empty_records(self):
        self.assertTrue(validate_csv(["id", "name"], [], COLS).ok)

    def test_missing_column(self):
        r = validate_csv(["id"], [], COLS)
        self.assertEqual(r.header_errors, ("missing required column: name",))

    def test_unexpected_and_duplicate(self):
        r = validate_csv(["id", "name", "x"], [], COLS)
        self.assertEqual(r.header_errors, ("unexpected column: x",))
        r = validate_csv(["id", "id", "name"], [], COLS)
        self.assertIn("duplicate header: id", r.header_errors)

    def test_row_errors_ordered(self):
        r = validate_csv(["id", "name"], [["x", ""], ["1"], ["2", "n"]], COLS)
        self.assertEqual([(e.row, e.column) for e in r.errors], [(1, "id"), (1, "name"), (2, "")])
        self.assertEqual(len(r.rows), 1)

    def test_bool(self):
        self.assertIs(coerce_value("Yes", "bool"), True)
        with self.assertRaises(ValueError):
            coerce_value("maybe", "bool")

    def test_invalid_inputs(self):
        with self.assertRaises(TypeError):
            validate_csv("id", [], COLS)
        with self.assertRaises(TypeError):
            validate_csv(["id"], "abc", COLS)
        with self.assertRaises(ValueError):
            validate_schema([Column("a", "date")])
        with self.assertRaises(ValueError):
            validate_schema([Column("a"), Column("a")])
        with self.assertRaises(ValueError):
            validate_schema([Column("")])
        with self.assertRaises(TypeError):
            validate_schema(["a"])
        with self.assertRaises(TypeError):
            coerce_value(1, "int")
        with self.assertRaises(ValueError):
            coerce_value("1", "nope")


if __name__ == "__main__":
    unittest.main()
