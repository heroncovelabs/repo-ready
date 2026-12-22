import unittest

from repo_ready.pg_ddl_jsonb_path_extractor import (
    MAX_DEPTH,
    MAX_IDENTIFIER_LENGTH,
    MAX_KEY_LENGTH,
    MAX_PATH_LENGTH,
    JsonbPathError,
    build_jsonb_extraction,
    normalize_jsonb_path,
    parse_jsonb_path,
)


class TestParseAndNormalize(unittest.TestCase):
    def test_keys_and_indexes(self) -> None:
        self.assertEqual(parse_jsonb_path("repo.owners[0].kind"), ("repo", "owners", 0, "kind"))
        self.assertEqual(parse_jsonb_path("[1][-1].Graded"), (1, -1, "Graded"))

    def test_dotted_number_is_a_key_not_an_index(self) -> None:
        self.assertEqual(parse_jsonb_path("a.0[0]"), ("a", "0", 0))

    def test_canonical_spelling(self) -> None:
        cases = {
            "repo.visibility": "repo.visibility",
            "  $.repo.visibility\n": "repo.visibility",
            "$[007].a-b": "[7].a-b",
            "a[-0]": "a[0]",
        }
        for path, expected in cases.items():
            with self.subTest(path=path):
                self.assertEqual(normalize_jsonb_path(path), expected)
                self.assertEqual(normalize_jsonb_path(expected), expected)

    def test_malformed_paths_are_rejected(self) -> None:
        paths = (
            "", "   ", "$", ".", ".a", "a.", "a..b", "$a", "$$.a", "$.", "a.[0]", "$.[0]",
            "a[0]b", "a[]", "a[", "a]", "a[x]", "a[+1]", "a[ 1]", "a[1.5]", "a b", "a. b",
            "-a", "a.*", "a[*]", "a['b']", 'a."b"', "caf\u00e9", "a[\u0661]", "a\x00", "\u00a0a",
        )
        for path in paths:
            with self.subTest(path=path), self.assertRaises(JsonbPathError):
                parse_jsonb_path(path)

    def test_error_message_reports_offset(self) -> None:
        with self.assertRaisesRegex(JsonbPathError, "^malformed path at offset 4$"):
            parse_jsonb_path("repo;drop")

    def test_non_string_path_raises_type_error(self) -> None:
        for value in (None, 1, b"a", ["a"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                normalize_jsonb_path(value)


class TestLimits(unittest.TestCase):
    def test_depth(self) -> None:
        self.assertEqual(len(parse_jsonb_path(".".join("a" * MAX_DEPTH))), MAX_DEPTH)
        with self.assertRaises(JsonbPathError):
            parse_jsonb_path(".".join("a" * (MAX_DEPTH + 1)))

    def test_key_length(self) -> None:
        self.assertEqual(parse_jsonb_path("k" * MAX_KEY_LENGTH), ("k" * MAX_KEY_LENGTH,))
        with self.assertRaises(JsonbPathError):
            parse_jsonb_path("k" * (MAX_KEY_LENGTH + 1))

    def test_path_length(self) -> None:
        padded = "a".ljust(MAX_PATH_LENGTH)
        self.assertEqual(parse_jsonb_path(padded), ("a",))
        with self.assertRaises(JsonbPathError):
            parse_jsonb_path(padded + " ")

    def test_index_range(self) -> None:
        self.assertEqual(parse_jsonb_path("[2147483647][-2147483648]"), (2147483647, -2147483648))
        for path in ("[2147483648]", "[-2147483649]"):
            with self.subTest(path=path), self.assertRaises(JsonbPathError):
                parse_jsonb_path(path)


class TestBuildExtraction(unittest.TestCase):
    def test_text_extraction_uses_double_arrow_last(self) -> None:
        self.assertEqual(
            build_jsonb_extraction("payload", "$.repo.owners[0].kind"),
            """("payload" -> 'repo' -> 'owners' -> 0 ->> 'kind')""",
        )

    def test_jsonb_extraction_keeps_single_arrows(self) -> None:
        self.assertEqual(
            build_jsonb_extraction("payload", "repos[-1]", as_text=False),
            """("payload" -> 'repos' -> -1)""",
        )

    def test_qualified_columns_are_quoted_per_part(self) -> None:
        self.assertEqual(build_jsonb_extraction("jobs.Payload", "a"), """("jobs"."Payload" ->> 'a')""")
        self.assertEqual(build_jsonb_extraction("app.jobs.payload", "[0]"), '("app"."jobs"."payload" ->> 0)')

    def test_identifier_length(self) -> None:
        name = "c" * MAX_IDENTIFIER_LENGTH
        self.assertEqual(build_jsonb_extraction(name, "a"), f"(\"{name}\" ->> 'a')")
        with self.assertRaises(JsonbPathError):
            build_jsonb_extraction(name + "c", "a")

    def test_unsafe_columns_are_rejected(self) -> None:
        columns = ("", "1col", "a b", 'a"b', "a..b", "a.", "a.b.c.d", "a;--", "payload\n", "caf\u00e9")
        for column in columns:
            with self.subTest(column=column), self.assertRaises(JsonbPathError):
                build_jsonb_extraction(column, "a")

    def test_injection_attempts_are_rejected(self) -> None:
        paths = ("a'", "a' OR '1'='1", "a\\", "a;DROP TABLE t", "a--x y", "a/*x*/", "a)::int")
        for path in paths:
            with self.subTest(path=path), self.assertRaises(JsonbPathError):
                build_jsonb_extraction("payload", path)

    def test_argument_types(self) -> None:
        with self.assertRaises(TypeError):
            build_jsonb_extraction(None, "a")
        with self.assertRaises(TypeError):
            build_jsonb_extraction("payload", None)
        with self.assertRaises(TypeError):
            build_jsonb_extraction("payload", "a", as_text=1)

    def test_equivalent_spellings_render_identically(self) -> None:
        self.assertEqual(
            build_jsonb_extraction("payload", " $.a[01] "),
            build_jsonb_extraction("payload", "a[1]"),
        )


if __name__ == "__main__":
    unittest.main()
