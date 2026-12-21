import unittest

from repo_ready.json_path_syntax_validator import (
    FromEndStep,
    IndexStep,
    JsonPathSyntaxError,
    KeyStep,
    is_valid_json_path,
    parse_json_path,
    validate_json_path,
)


class TestValid(unittest.TestCase):
    def test_valid_paths(self) -> None:
        for path in [
            "$",
            "$.a",
            "$.a.b.c",
            "$._x1",
            "$[0]",
            "$.a[12].b",
            "$.a[#-1]",
            "$.a[#]",
            "$[#-10][0]",
            '$."a b"',
            '$."a.b"[1]',
            '$."q\\"x"',
            "$.a[0][1]",
        ]:
            with self.subTest(path=path):
                self.assertIsNone(validate_json_path(path))
                self.assertTrue(is_valid_json_path(path))

    def test_parse_steps(self) -> None:
        self.assertEqual(
            parse_json_path('$.a[3]."b c"[#-2][#]'),
            (KeyStep("a"), IndexStep(3), KeyStep("b c"), FromEndStep(2), FromEndStep(0)),
        )
        self.assertEqual(parse_json_path("$"), ())
        self.assertEqual(parse_json_path('$."q\\"x\\\\"'), (KeyStep('q"x\\'),))


class TestInvalid(unittest.TestCase):
    def test_invalid_paths(self) -> None:
        for path in [
            "",
            "a.b",
            ".a",
            "$a",
            "$.",
            "$..a",
            "$.1a",
            "$.a-b",
            "$.a b",
            " $.a",
            "$.a ",
            "$[",
            "$[]",
            "$[a]",
            "$[-1]",
            "$[01]",
            "$[1",
            "$[1]]",
            "$[#-0]",
            "$[#-]",
            "$[#-a]",
            "$[#+1]",
            "$[# -1]",
            "$[*]",
            "$.*",
            '$."',
            '$.""',
            '$."a',
            '$."a\\n"',
            '$."a"b',
            "$.a[1]x",
            "$[1.5]",
        ]:
            with self.subTest(path=path):
                self.assertIsNotNone(validate_json_path(path))
                self.assertFalse(is_valid_json_path(path))

    def test_error_position_and_message(self) -> None:
        with self.assertRaises(JsonPathSyntaxError) as ctx:
            parse_json_path("$.a[01]")
        self.assertEqual(ctx.exception.position, 4)
        self.assertEqual(validate_json_path("a"), "path must start with '$' at position 0")

    def test_non_string(self) -> None:
        self.assertFalse(is_valid_json_path(None))
        self.assertFalse(is_valid_json_path(5))
        with self.assertRaises(TypeError):
            parse_json_path(5)  # type: ignore[arg-type]

    def test_deterministic(self) -> None:
        self.assertEqual(validate_json_path("$.a[#-0]"), validate_json_path("$.a[#-0]"))


if __name__ == "__main__":
    unittest.main()
