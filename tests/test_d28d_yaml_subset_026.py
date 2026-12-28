import dataclasses
import unittest

from repo_ready.d28d_yaml_subset_026 import (
    MAX_DEPTH,
    MAX_NUMBER_LENGTH,
    Document,
    Entry,
    YamlSubsetError,
    parse_yaml_subset,
)


def value_of(source: str) -> object:
    return parse_yaml_subset(f"k: {source}").to_dict()["k"]


def nested(levels: int) -> str:
    opening = "".join(f"{'  ' * i}k:\n" for i in range(levels - 1))
    return f"{opening}{'  ' * (levels - 1)}k: 1\n"


class TestParsing(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n", "   \n\n", "# only\n  # comments\n", "\r\n"):
            with self.subTest(text=text):
                self.assertEqual(parse_yaml_subset(text), Document())

    def test_nested_document_keeps_order_and_line_numbers(self) -> None:
        document = parse_yaml_subset("# head\nz: 1\nb: # note\n  y: two\n\n  a:\n    c: null\nlast: true\n")
        inner = (Entry("c", None, 7),)
        self.assertEqual(
            document.entries,
            (
                Entry("z", 1, 2),
                Entry("b", (Entry("y", "two", 4), Entry("a", inner, 6)), 3),
                Entry("last", True, 8),
            ),
        )
        self.assertEqual(list(document.to_dict()), ["z", "b", "last"])
        self.assertEqual(document.to_dict()["b"], {"y": "two", "a": {"c": None}})

    def test_crlf(self) -> None:
        self.assertEqual(parse_yaml_subset("a: 1\r\nb: x\r\n").to_dict(), {"a": 1, "b": "x"})

    def test_same_key_in_different_mappings(self) -> None:
        document = parse_yaml_subset("a:\n  k: 1\nk: 2\n")
        self.assertEqual(document.to_dict(), {"a": {"k": 1}, "k": 2})

    def test_typed_scalars(self) -> None:
        cases = {
            "null": None,
            "true": True,
            "false": False,
            "0": 0,
            "-12": -12,
            "1.5": 1.5,
            "-2e3": -2000.0,
            "0.0": 0.0,
            "plain text": "plain text",
            "/usr/bin": "/usr/bin",
            "http://host:80/a#b": "http://host:80/a#b",
            "value # comment": "value",
            "7 # comment": 7,
            '"true"': "true",
            '""': "",
            '"a # b: c" # comment': "a # b: c",
            r'"q\" s\\ n\n r\r t\t"': 'q" s\\ n\n r\r t\t',
            "'it''s \\n'": "it's \\n",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                result = value_of(source)
                self.assertEqual(result, expected)
                self.assertIs(type(result), type(expected))

    def test_results_are_frozen(self) -> None:
        document = parse_yaml_subset("a: 1")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            document.entries[0].value = 2  # type: ignore[misc]


class TestBoundaries(unittest.TestCase):
    def test_depth_limit(self) -> None:
        parse_yaml_subset(nested(MAX_DEPTH))
        with self.assertRaises(YamlSubsetError) as ctx:
            parse_yaml_subset(nested(MAX_DEPTH + 1))
        self.assertEqual(ctx.exception.line, MAX_DEPTH + 1)

    def test_number_length_limit(self) -> None:
        self.assertEqual(value_of("9" * MAX_NUMBER_LENGTH), int("9" * MAX_NUMBER_LENGTH))
        with self.assertRaises(YamlSubsetError):
            value_of("9" * (MAX_NUMBER_LENGTH + 1))


class TestErrors(unittest.TestCase):
    def test_non_string_input(self) -> None:
        for bad in (None, b"a: 1", 1):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_yaml_subset(bad)  # type: ignore[arg-type]

    def test_malformed_values(self) -> None:
        for source in (
            "True", "NULL", "yes", "Off", "~", "007", "+1", ".5", "1.", "1_000", "0x1F",
            ".nan", "1e999", "1e-999", "[1]", "{a: 1}", "&a", "*a", "!tag", "|", ">", "- x",
            "a: b", "a:", '"open', "'open", '"a" b', '"a"#c', r'"\x"', '"end\\"',
        ):
            with self.subTest(source=source), self.assertRaises(YamlSubsetError):
                value_of(source)

    def test_malformed_lines_report_line_number(self) -> None:
        cases = (
            ("just text", 1),
            ("- item", 1),
            ("---", 1),
            ("a:1", 1),
            ("a : 1", 1),
            (": 1", 1),
            ("1a: 1", 1),
            ("ok: 1\n\tb: 2", 2),
            ("a: x\ty", 1),
            ("a: 1\r", 1),
            ("a: 1\u2028b: 2", 1),
            ("a:\n   b: 1", 2),
            ("  a: 1", 1),
            ("a: 1\n  b: 2", 2),
            ("a:\n    b: 1", 2),
            ("a:", 1),
            ("a:\nb: 1", 1),
            ("a: 1\n# c\na: 2", 3),
            ("a:\n  b: 1\n  b: 2", 3),
        )
        for text, line in cases:
            with self.subTest(text=text):
                with self.assertRaises(YamlSubsetError) as ctx:
                    parse_yaml_subset(text)
                self.assertEqual(ctx.exception.line, line)

    def test_error_message(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_yaml_subset("a: 1\na: 2")
        self.assertEqual(str(ctx.exception), "line 2: duplicate key 'a'")


if __name__ == "__main__":
    unittest.main()
