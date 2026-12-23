import unittest
from types import MappingProxyType

from repo_ready.env_template_substitutor_m23p1 import (
    MissingVariableError,
    Placeholder,
    TemplateSubstitutionError,
    TemplateSyntaxError,
    find_placeholders,
    required_variables,
    substitute,
)


class TestSubstituteHappyPaths(unittest.TestCase):
    def test_plain_text_is_unchanged(self) -> None:
        self.assertEqual(substitute("plain text", {}), "plain text")

    def test_empty_template(self) -> None:
        self.assertEqual(substitute("", {}), "")

    def test_single_variable(self) -> None:
        self.assertEqual(substitute("host=${HOST}", {"HOST": "db"}), "host=db")

    def test_multiple_and_repeated_variables(self) -> None:
        result = substitute(
            "${A}-${B}-${A}", {"A": "x", "B": "y", "UNUSED": "z"}
        )
        self.assertEqual(result, "x-y-x")

    def test_adjacent_placeholders(self) -> None:
        self.assertEqual(substitute("${A}${B}", {"A": "1", "B": "2"}), "12")

    def test_default_used_when_missing(self) -> None:
        self.assertEqual(substitute("port=${PORT:-5432}", {}), "port=5432")

    def test_default_used_when_empty(self) -> None:
        self.assertEqual(substitute("${PORT:-5432}", {"PORT": ""}), "5432")

    def test_mapping_value_wins_over_default(self) -> None:
        self.assertEqual(substitute("${PORT:-5432}", {"PORT": "6543"}), "6543")

    def test_empty_default(self) -> None:
        self.assertEqual(substitute("[${OPT:-}]", {}), "[]")

    def test_default_may_contain_special_characters(self) -> None:
        self.assertEqual(
            substitute("${URL:-http://a:b@h/p?q=1&r=$x}", {}),
            "http://a:b@h/p?q=1&r=$x",
        )

    def test_default_containing_operator_is_literal(self) -> None:
        self.assertEqual(substitute("${A:-b:-c}", {}), "b:-c")

    def test_default_is_not_expanded(self) -> None:
        self.assertEqual(substitute("${A:-${B}", {"B": "no"}), "${B")

    def test_empty_value_without_default_is_kept(self) -> None:
        self.assertEqual(substitute("[${A}]", {"A": ""}), "[]")

    def test_values_are_not_reexpanded(self) -> None:
        self.assertEqual(substitute("${A}", {"A": "${B}"}), "${B}")

    def test_dollar_escape(self) -> None:
        self.assertEqual(substitute("cost $$5 ${A}", {"A": "x"}), "cost $5 x")
        self.assertEqual(substitute("$${A}", {}), "${A}")

    def test_bare_dollar_is_literal(self) -> None:
        self.assertEqual(substitute("$HOME $ end$", {}), "$HOME $ end$")

    def test_underscore_and_digit_names(self) -> None:
        self.assertEqual(
            substitute("${_X}${A_1}", {"_X": "u", "A_1": "d"}), "ud"
        )

    def test_unicode_and_multiline(self) -> None:
        self.assertEqual(
            substitute("é ${A}\nline2 ${B:-ü}", {"A": "日本"}),
            "é 日本\nline2 ü",
        )

    def test_accepts_read_only_mapping(self) -> None:
        mapping = MappingProxyType({"A": "x"})
        self.assertEqual(substitute("${A}", mapping), "x")

    def test_does_not_mutate_mapping(self) -> None:
        mapping = {"A": "x"}
        substitute("${A}${B:-y}", mapping)
        self.assertEqual(mapping, {"A": "x"})

    def test_deterministic_output(self) -> None:
        mapping = {"A": "1", "B": "2"}
        results = {substitute("${A}/${B}/${C:-3}", mapping) for _ in range(5)}
        self.assertEqual(results, {"1/2/3"})


class TestMissingVariables(unittest.TestCase):
    def test_single_missing_variable(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            substitute("${HOST}", {})
        self.assertEqual(ctx.exception.names, ("HOST",))
        self.assertIn("HOST", str(ctx.exception))

    def test_all_missing_reported_sorted_and_unique(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            substitute("${Z} ${A} ${Z} ${M:-ok} ${B}", {"B": "b"})
        self.assertEqual(ctx.exception.names, ("A", "Z"))
        self.assertEqual(
            str(ctx.exception), "missing template variables: A, Z"
        )

    def test_lookup_is_case_sensitive(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            substitute("${host}", {"HOST": "db"})
        self.assertEqual(ctx.exception.names, ("host",))

    def test_error_hierarchy(self) -> None:
        for error in (MissingVariableError, TemplateSyntaxError):
            with self.subTest(error=error):
                self.assertTrue(issubclass(error, TemplateSubstitutionError))
        self.assertTrue(issubclass(TemplateSubstitutionError, ValueError))


class TestSyntaxErrors(unittest.TestCase):
    def assert_syntax_error(self, template: str, position: int) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            substitute(template, {"A": "x"})
        self.assertEqual(ctx.exception.position, position)
        self.assertIn(f"offset {position}", str(ctx.exception))

    def test_unterminated_placeholder(self) -> None:
        self.assert_syntax_error("abc ${A", 4)
        self.assert_syntax_error("${", 0)

    def test_empty_name(self) -> None:
        self.assert_syntax_error("x${}", 1)
        self.assert_syntax_error("${:-d}", 0)

    def test_invalid_names(self) -> None:
        templates = ("${1A}", "${A-B}", "${A B}", "${ A}", "${A:d}", "${A-d}")
        for template in templates:
            with self.subTest(template=template):
                self.assert_syntax_error(template, 0)

    def test_syntax_error_takes_precedence_over_missing(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            substitute("${MISSING} ${", {})


class TestInvalidInput(unittest.TestCase):
    def test_template_must_be_str(self) -> None:
        for template in (None, b"${A}", 1):
            with self.subTest(template=template):
                with self.assertRaises(TypeError):
                    substitute(template, {})  # type: ignore[arg-type]

    def test_mapping_must_be_mapping(self) -> None:
        for mapping in (None, [("A", "x")], "A=x"):
            with self.subTest(mapping=mapping):
                with self.assertRaises(TypeError):
                    substitute("${A}", mapping)  # type: ignore[arg-type]

    def test_mapping_keys_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            substitute("x", {1: "x"})  # type: ignore[dict-item]

    def test_mapping_keys_must_be_valid_names(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid variable name"):
            substitute("x", {"BAD-NAME": "x"})

    def test_mapping_values_must_be_str(self) -> None:
        for value in (None, 1, b"x"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "'A'"):
                    substitute("${A}", {"A": value})  # type: ignore[dict-item]


class TestIntrospection(unittest.TestCase):
    def test_find_placeholders(self) -> None:
        self.assertEqual(
            find_placeholders("a${X}b${Y:-d}$${Z}"),
            (
                Placeholder(name="X", default=None, start=1, end=5),
                Placeholder(name="Y", default="d", start=6, end=13),
            ),
        )

    def test_find_placeholders_empty(self) -> None:
        self.assertEqual(find_placeholders("plain $text"), ())

    def test_find_placeholders_rejects_bad_syntax(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            find_placeholders("${")

    def test_required_variables(self) -> None:
        self.assertEqual(
            required_variables("${B} ${A} ${B} ${C:-x} ${D:-}"), ("A", "B")
        )

    def test_required_variables_type_check(self) -> None:
        with self.assertRaises(TypeError):
            required_variables(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
