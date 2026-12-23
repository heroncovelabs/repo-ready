import unittest

from repo_ready.kv_header_quoted_parser_a23p1_d23m2_044 import KVParseError, parse_params


class TestParse(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(parse_params(""), {})
        self.assertEqual(parse_params("  \t"), {})

    def test_tokens(self) -> None:
        self.assertEqual(parse_params("a=b; C=d"), {"a": "b", "c": "d"})
        self.assertEqual(list(parse_params("z=1;a=2")), ["z", "a"])

    def test_quoted(self) -> None:
        self.assertEqual(parse_params('a="x y;z"'), {"a": "x y;z"})
        self.assertEqual(parse_params('a=""'), {"a": ""})

    def test_escapes(self) -> None:
        self.assertEqual(parse_params(r'a="q\"r\\s"'), {"a": 'q"r\\s'})
        self.assertEqual(parse_params(r'a="\x"'), {"a": "x"})

    def test_whitespace(self) -> None:
        self.assertEqual(parse_params(' a=b ;\tc="d" '), {"a": "b", "c": "d"})

    def test_duplicates(self) -> None:
        with self.assertRaises(KVParseError):
            parse_params("a=1; A=2")
        self.assertEqual(parse_params("a=1; a=2", allow_duplicates=True), {"a": "2"})


class TestErrors(unittest.TestCase):
    def test_invalid(self) -> None:
        bad = [
            'a="open',
            'a="open\\',
            'a="x"y',
            "a",
            "a=",
            "=b",
            "a=b;",
            "a=b;;c=d",
            ";a=b",
            "a=b c=d",
            "a b=c",
            "a=b,c",
            'a="x\ny"',
            'a="x\\\ny"',
            "a=\"x\x00\"",
            "a=b\"c\"",
        ]
        for s in bad:
            with self.subTest(s=s):
                with self.assertRaises(KVParseError):
                    parse_params(s)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(KVParseError, ValueError))

    def test_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_params(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
