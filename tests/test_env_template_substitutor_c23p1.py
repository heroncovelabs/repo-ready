import os
import unittest
from types import MappingProxyType
from unittest import mock

from repo_ready.env_template_substitutor_c23p1 import (
    MissingVariableError,
    Placeholder,
    TemplateSubstitutionError,
    TemplateSyntaxError,
    find_placeholders,
    substitute_env_template,
)


class TestSubstituteHappyPaths(unittest.TestCase):
    def test_simple_placeholder(self) -> None:
        self.assertEqual(substitute_env_template("${HOST}", {"HOST": "db"}), "db")

    def test_multiple_placeholders_and_literal_text(self) -> None:
        result = substitute_env_template(
            "postgres://${USER}@${HOST}:${PORT}/app",
            {"USER": "app", "HOST": "db.local", "PORT": "5432"},
        )
        self.assertEqual(result, "postgres://app@db.local:5432/app")

    def test_repeated_placeholder(self) -> None:
        self.assertEqual(substitute_env_template("${A}-${A}", {"A": "x"}), "x-x")

    def test_template_without_placeholders_is_unchanged(self) -> None:
        self.assertEqual(substitute_env_template("plain text", {}), "plain text")

    def test_empty_template(self) -> None:
        self.assertEqual(substitute_env_template("", {"A": "x"}), "")

    def test_default_used_when_missing(self) -> None:
        self.assertEqual(substitute_env_template("${PORT:-8080}", {}), "8080")

    def test_default_used_when_empty(self) -> None:
        self.assertEqual(substitute_env_template("${PORT:-8080}", {"PORT": ""}), "8080")

    def test_value_wins_over_default(self) -> None:
        self.assertEqual(substitute_env_template("${PORT:-8080}", {"PORT": "9000"}), "9000")

    def test_empty_default(self) -> None:
        self.assertEqual(substitute_env_template("[${X:-}]", {}), "[]")

    def test_default_with_special_characters(self) -> None:
        self.assertEqual(
            substitute_env_template("${URL:-http://a:b@h/p?q=1}", {}), "http://a:b@h/p?q=1"
        )

    def test_default_is_not_expanded(self) -> None:
        self.assertEqual(substitute_env_template("${A:-$B}", {"B": "no"}), "$B")

    def test_empty_value_without_default_is_kept(self) -> None:
        self.assertEqual(substitute_env_template("[${A}]", {"A": ""}), "[]")

    def test_values_are_not_rescanned(self) -> None:
        self.assertEqual(
            substitute_env_template("${A}", {"A": "${B}", "B": "nope"}), "${B}"
        )

    def test_dollar_escape(self) -> None:
        self.assertEqual(substitute_env_template("$${A}", {"A": "x"}), "${A}")
        self.assertEqual(substitute_env_template("cost $$5", {}), "cost $5")

    def test_bare_dollar_kept(self) -> None:
        self.assertEqual(substitute_env_template("$HOME and $ and $", {}), "$HOME and $ and $")

    def test_names_with_underscores_and_digits(self) -> None:
        mapping = {"_A1": "a", "b_2": "b"}
        self.assertEqual(substitute_env_template("${_A1}${b_2}", mapping), "ab")

    def test_names_are_case_sensitive(self) -> None:
        with self.assertRaises(MissingVariableError):
            substitute_env_template("${host}", {"HOST": "db"})

    def test_multiline_template(self) -> None:
        template = "A=${A}\nB=${B:-two}\n"
        self.assertEqual(substitute_env_template(template, {"A": "one"}), "A=one\nB=two\n")

    def test_unicode_values(self) -> None:
        self.assertEqual(substitute_env_template("${G}", {"G": "héllo ✓"}), "héllo ✓")

    def test_accepts_any_mapping(self) -> None:
        mapping = MappingProxyType({"A": "x"})
        self.assertEqual(substitute_env_template("${A}", mapping), "x")

    def test_ignores_process_environment(self) -> None:
        with mock.patch.dict(os.environ, {"ONLY_IN_ENV": "leak"}):
            with self.assertRaises(MissingVariableError):
                substitute_env_template("${ONLY_IN_ENV}", {})

    def test_mapping_not_mutated(self) -> None:
        mapping = {"A": "x"}
        substitute_env_template("${A}${B:-y}", mapping)
        self.assertEqual(mapping, {"A": "x"})

    def test_deterministic(self) -> None:
        template = "${A}/${B:-b}/$$"
        mapping = {"A": "a"}
        results = {substitute_env_template(template, mapping) for _ in range(5)}
        self.assertEqual(results, {"a/b/$"})


class TestMissingVariables(unittest.TestCase):
    def test_missing_variable_raises(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            substitute_env_template("${A}", {})
        self.assertEqual(ctx.exception.names, ("A",))
        self.assertIn("A", str(ctx.exception))

    def test_all_missing_reported_once_in_order(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            substitute_env_template("${C}${A}${OK}${C}${B:-d}${B}", {"OK": "1"})
        self.assertEqual(ctx.exception.names, ("C", "A", "B"))
        self.assertEqual(str(ctx.exception), "missing template variable(s): C, A, B")

    def test_is_value_error_subclass(self) -> None:
        with self.assertRaises(ValueError):
            substitute_env_template("${A}", {})
        with self.assertRaises(TemplateSubstitutionError):
            substitute_env_template("${A}", {})


class TestSyntaxErrors(unittest.TestCase):
    def assert_syntax_error(self, template: str, offset: int) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            substitute_env_template(template, {"A": "x"})
        self.assertEqual(ctx.exception.offset, offset)
        self.assertIsInstance(ctx.exception, TemplateSubstitutionError)

    def test_unterminated(self) -> None:
        self.assert_syntax_error("abc ${A", 4)

    def test_empty_placeholder(self) -> None:
        self.assert_syntax_error("${}", 0)

    def test_invalid_name_starting_with_digit(self) -> None:
        self.assert_syntax_error("x${1A}", 1)

    def test_invalid_name_characters(self) -> None:
        self.assert_syntax_error("${A-B}", 0)

    def test_whitespace_in_placeholder(self) -> None:
        self.assert_syntax_error("${ A }", 0)

    def test_unsupported_operator(self) -> None:
        self.assert_syntax_error("${A:=x}", 0)
        self.assert_syntax_error("${A-x}", 0)

    def test_syntax_error_reported_before_missing(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            substitute_env_template("${MISSING} ${", {})

    def test_message_includes_offset(self) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            substitute_env_template("${}", {})
        self.assertIn("offset 0", str(ctx.exception))


class TestInvalidInputTypes(unittest.TestCase):
    def test_non_string_template(self) -> None:
        with self.assertRaises(TypeError):
            substitute_env_template(b"${A}", {"A": "x"})  # type: ignore[arg-type]

    def test_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            substitute_env_template("${A}", [("A", "x")])  # type: ignore[arg-type]

    def test_non_string_key(self) -> None:
        with self.assertRaises(TypeError):
            substitute_env_template("x", {1: "x"})  # type: ignore[dict-item]

    def test_non_string_value(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            substitute_env_template("${A}", {"A": 5})  # type: ignore[dict-item]
        self.assertIn("'A'", str(ctx.exception))

    def test_none_value(self) -> None:
        with self.assertRaises(TypeError):
            substitute_env_template("${A:-d}", {"A": None})  # type: ignore[dict-item]


class TestFindPlaceholders(unittest.TestCase):
    def test_returns_placeholders_in_order(self) -> None:
        found = find_placeholders("a ${X} $${Y} ${Z:-d}")
        self.assertEqual(
            found,
            (
                Placeholder(name="X", default=None, start=2, end=6),
                Placeholder(name="Z", default="d", start=13, end=20),
            ),
        )

    def test_no_placeholders(self) -> None:
        self.assertEqual(find_placeholders("$HOME $$"), ())

    def test_invalid_template(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            find_placeholders("${")
        with self.assertRaises(TypeError):
            find_placeholders(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
