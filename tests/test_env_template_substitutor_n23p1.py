import unittest

from repo_ready import env_template_substitutor_n23p1 as module
from repo_ready.env_template_substitutor_n23p1 import (
    EnvTemplateError,
    MalformedPlaceholderError,
    MissingVariableError,
    substitute_env_template,
    substituteEnvTemplate,
)


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in module.__all__:
            self.assertTrue(hasattr(module, name), name)

    def test_alias(self) -> None:
        self.assertIs(substituteEnvTemplate, substitute_env_template)

    def test_error_hierarchy(self) -> None:
        self.assertTrue(issubclass(EnvTemplateError, ValueError))
        self.assertTrue(issubclass(MalformedPlaceholderError, EnvTemplateError))
        self.assertTrue(issubclass(MissingVariableError, EnvTemplateError))


class TestHappyPath(unittest.TestCase):
    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(substitute_env_template("no placeholders", {}), "no placeholders")

    def test_empty_template(self) -> None:
        self.assertEqual(substitute_env_template("", {"A": "1"}), "")

    def test_simple_substitution(self) -> None:
        self.assertEqual(substitute_env_template("http://${HOST}:${PORT}/", {"HOST": "h", "PORT": "80"}), "http://h:80/")

    def test_same_variable_twice(self) -> None:
        self.assertEqual(substitute_env_template("${A}-${A}", {"A": "x"}), "x-x")

    def test_default_used_when_unset(self) -> None:
        self.assertEqual(substitute_env_template("${PORT:-8000}", {}), "8000")

    def test_default_used_when_empty(self) -> None:
        self.assertEqual(substitute_env_template("${PORT:-8000}", {"PORT": ""}), "8000")

    def test_value_wins_over_default(self) -> None:
        self.assertEqual(substitute_env_template("${PORT:-8000}", {"PORT": "9000"}), "9000")

    def test_empty_default_allowed(self) -> None:
        self.assertEqual(substitute_env_template("[${A:-}]", {}), "[]")

    def test_default_text_is_literal(self) -> None:
        self.assertEqual(substitute_env_template("${A:-a b/c:d}", {}), "a b/c:d")

    def test_dollar_without_brace_is_copied(self) -> None:
        self.assertEqual(substitute_env_template("cost $5 and $HOME", {"HOME": "x"}), "cost $5 and $HOME")

    def test_trailing_dollar_copied(self) -> None:
        self.assertEqual(substitute_env_template("end$", {}), "end$")

    def test_value_containing_placeholder_text_not_reexpanded(self) -> None:
        self.assertEqual(substitute_env_template("${A}", {"A": "${B}", "B": "x"}), "${B}")

    def test_values_are_not_stripped(self) -> None:
        self.assertEqual(substitute_env_template("[${A}]", {"A": " v "}), "[ v ]")

    def test_mapping_not_modified(self) -> None:
        variables = {"A": "1"}
        substitute_env_template("${A}", variables)
        self.assertEqual(variables, {"A": "1"})

    def test_deterministic(self) -> None:
        template = "${A}${B:-z}${C:-q}"
        first = substitute_env_template(template, {"A": "1", "B": "2"})
        second = substitute_env_template(template, {"B": "2", "A": "1"})
        self.assertEqual(first, second)
        self.assertEqual(first, "12q")


class TestMissingVariables(unittest.TestCase):
    def test_missing_without_default_raises(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            substitute_env_template("x=${API_KEY}", {})
        self.assertEqual(ctx.exception.name, "API_KEY")
        self.assertIn("API_KEY", str(ctx.exception))

    def test_empty_value_without_default_is_returned(self) -> None:
        self.assertEqual(substitute_env_template("[${A}]", {"A": ""}), "[]")

    def test_first_missing_variable_reported(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            substitute_env_template("${B} ${A}", {})
        self.assertEqual(ctx.exception.name, "B")

    def test_failure_returns_nothing(self) -> None:
        with self.assertRaises(EnvTemplateError):
            substitute_env_template("ok ${A} then ${MISSING}", {"A": "1"})

    def test_error_does_not_echo_values(self) -> None:
        secret = "s3cr3t" + "value"
        with self.assertRaises(MissingVariableError) as ctx:
            substitute_env_template("${TOKEN} ${OTHER}", {"TOKEN": secret})
        self.assertNotIn(secret, str(ctx.exception))

    def test_missing_is_caught_as_value_error(self) -> None:
        with self.assertRaises(ValueError):
            substitute_env_template("${NOPE}", {})


class TestMalformedPlaceholders(unittest.TestCase):
    def test_unterminated(self) -> None:
        for template in ["${A", "x ${", "${A:-b"]:
            with self.subTest(template=template):
                with self.assertRaises(MalformedPlaceholderError):
                    substitute_env_template(template, {"A": "1"})

    def test_invalid_names(self) -> None:
        for template in ["${}", "${1A}", "${A-B}", "${A B}", "${a.b}", "${:-x}", "${-x}"]:
            with self.subTest(template=template):
                with self.assertRaises(MalformedPlaceholderError):
                    substitute_env_template(template, {})

    def test_unsupported_default_syntax(self) -> None:
        with self.assertRaises(MalformedPlaceholderError):
            substitute_env_template("${A:B}", {"A": "1"})
        with self.assertRaises(MalformedPlaceholderError):
            substitute_env_template("${A-B}", {"A": "1"})

    def test_nested_placeholder_rejected(self) -> None:
        with self.assertRaises(MalformedPlaceholderError):
            substitute_env_template("${A:-${B}}", {"B": "x"})

    def test_malformed_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            substitute_env_template("${", {})


class TestTypeErrors(unittest.TestCase):
    def test_template_must_be_string(self) -> None:
        for template in [None, b"${A}", 3]:
            with self.subTest(template=template):
                with self.assertRaises(TypeError):
                    substitute_env_template(template, {})  # type: ignore[arg-type]

    def test_variables_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            substitute_env_template("${A}", [("A", "1")])  # type: ignore[arg-type]

    def test_keys_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            substitute_env_template("", {1: "x"})  # type: ignore[dict-item]

    def test_values_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            substitute_env_template("${A}", {"A": 1})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            substitute_env_template("", {"A": None})  # type: ignore[dict-item]


if __name__ == "__main__":
    unittest.main()
