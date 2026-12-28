import unittest
from dataclasses import FrozenInstanceError

from repo_ready import d28f_env_resolve_136 as mod
from repo_ready.d28f_env_resolve_136 import (
    EnvCycleError,
    EnvTemplateError,
    ExpandResult,
    MissingReference,
    ResolvedEnv,
    expand_template,
    resolve_env,
)


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in mod.__all__:
            self.assertTrue(hasattr(mod, name), name)

    def test_error_hierarchy(self) -> None:
        self.assertTrue(issubclass(EnvTemplateError, ValueError))
        self.assertTrue(issubclass(EnvCycleError, EnvTemplateError))


class TestExpandHappyPath(unittest.TestCase):
    def test_plain_text_passes_through(self) -> None:
        self.assertEqual(expand_template("hello world"), ExpandResult("hello world", ()))

    def test_empty_template(self) -> None:
        self.assertEqual(expand_template(""), ExpandResult("", ()))

    def test_simple_reference(self) -> None:
        result = expand_template("http://${HOST}:8080", [{"HOST": "example.com"}])
        self.assertEqual(result, ExpandResult("http://example.com:8080", ()))

    def test_default_used_when_undefined(self) -> None:
        result = expand_template("${PORT:-8000}", [{}])
        self.assertEqual(result, ExpandResult("8000", ()))

    def test_default_used_when_empty(self) -> None:
        self.assertEqual(expand_template("${PORT:-8000}", [{"PORT": ""}]).text, "8000")

    def test_default_not_used_when_set(self) -> None:
        self.assertEqual(expand_template("${PORT:-8000}", [{"PORT": "9000"}]).text, "9000")

    def test_empty_default(self) -> None:
        self.assertEqual(expand_template("[${X:-}]", []), ExpandResult("[]", ()))

    def test_dollar_escape(self) -> None:
        self.assertEqual(expand_template("cost $$5 and $HOME"), ExpandResult("cost $5 and $HOME", ()))

    def test_nested_default(self) -> None:
        layers = [{"B": "bee"}]
        self.assertEqual(expand_template("${A:-${B:-cee}}", layers).text, "bee")
        self.assertEqual(expand_template("${A:-${C:-cee}}", layers).text, "cee")

    def test_layer_priority_first_wins(self) -> None:
        layers = [{"X": "high"}, {"X": "low", "Y": "y"}]
        self.assertEqual(expand_template("${X}-${Y}", layers).text, "high-y")

    def test_transitive_reference_across_layers(self) -> None:
        layers = [{"URL": "http://${HOST}/"}, {"HOST": "h", "URL": "ignored"}]
        self.assertEqual(expand_template("${URL}", layers).text, "http://h/")

    def test_default_contains_colon_and_braces_text(self) -> None:
        self.assertEqual(expand_template("${X:-a:b}", []).text, "a:b")


class TestMissingReferences(unittest.TestCase):
    def test_missing_without_default_is_reported(self) -> None:
        result = expand_template("${B}${A}${B}", [])
        self.assertEqual(result, ExpandResult("", ("A", "B")))

    def test_missing_with_default_not_reported(self) -> None:
        self.assertEqual(expand_template("${A:-x}", []).missing, ())

    def test_empty_but_defined_is_not_missing(self) -> None:
        self.assertEqual(expand_template("${A}", [{"A": ""}]).missing, ())

    def test_resolve_reports_missing_with_owner(self) -> None:
        env = resolve_env([{"URL": "http://${HOST}", "PATH_X": "${ROOT}/x"}])
        self.assertEqual(env.values, {"PATH_X": "/x", "URL": "http://"})
        self.assertEqual(
            env.missing,
            (
                MissingReference("PATH_X", "ROOT"),
                MissingReference("URL", "HOST"),
            ),
        )


class TestResolveEnv(unittest.TestCase):
    def test_empty_layers(self) -> None:
        self.assertEqual(resolve_env([]), ResolvedEnv({}, ()))

    def test_empty_layer(self) -> None:
        self.assertEqual(resolve_env([{}]), ResolvedEnv({}, ()))

    def test_values_sorted_by_name(self) -> None:
        env = resolve_env([{"Z": "1", "A": "2", "M": "3"}])
        self.assertEqual(list(env.values), ["A", "M", "Z"])

    def test_layered_resolution(self) -> None:
        env = resolve_env(
            [
                {"DB_URL": "postgres://${DB_HOST:-localhost}:${DB_PORT:-5432}/app"},
                {"DB_HOST": "db.internal", "DB_PORT": "", "API": "${DB_URL}"},
            ]
        )
        self.assertEqual(env.values["DB_URL"], "postgres://db.internal:5432/app")
        self.assertEqual(env.values["API"], "postgres://db.internal:5432/app")
        self.assertEqual(env.missing, ())

    def test_higher_layer_overrides_lower(self) -> None:
        env = resolve_env([{"A": "top"}, {"A": "bottom", "B": "${A}"}])
        self.assertEqual(env.values, {"A": "top", "B": "top"})

    def test_result_is_frozen(self) -> None:
        env = resolve_env([{"A": "1"}])
        with self.assertRaises(FrozenInstanceError):
            env.missing = ()  # type: ignore[misc]

    def test_deterministic(self) -> None:
        layers = [{"B": "${A}", "A": "x"}, {"C": "${B}-${Q:-q}"}]
        self.assertEqual(resolve_env(layers), resolve_env(list(layers)))


class TestAwkwardInputs(unittest.TestCase):
    def test_missing_inside_default_is_reported(self) -> None:
        self.assertEqual(expand_template("${A:-${B}}", []), ExpandResult("", ("B",)))

    def test_default_not_expanded_when_set(self) -> None:
        self.assertEqual(expand_template("${A:-${B}}", [{"A": "x"}]), ExpandResult("x", ()))

    def test_braces_inside_default(self) -> None:
        self.assertEqual(expand_template("${A:-{x}}", []).text, "{x}")

    def test_stray_closing_brace_is_literal(self) -> None:
        self.assertEqual(expand_template("${A:-x}}", []).text, "x}")

    def test_trailing_dollar_after_reference(self) -> None:
        self.assertEqual(expand_template("${A}$", [{"A": "a"}]).text, "a$")

    def test_dollar_inside_default(self) -> None:
        self.assertEqual(expand_template("${A:-$}", []).text, "$")

    def test_diamond_dependency_is_not_a_cycle(self) -> None:
        env = resolve_env([{"A": "${C}", "B": "${C}", "C": "c", "D": "${A}${B}"}])
        self.assertEqual(env.values["D"], "cc")

    def test_missing_lists_every_owner_sorted(self) -> None:
        env = resolve_env([{"Z": "${Q}", "A": "${Q}${M}"}])
        self.assertEqual(
            env.missing,
            (MissingReference("A", "M"), MissingReference("A", "Q"), MissingReference("Z", "Q")),
        )


class TestCycles(unittest.TestCase):
    def test_direct_self_reference(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "${A}"}])
        self.assertEqual(ctx.exception.path, ("A", "A"))

    def test_two_step_cycle_path(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "${B}", "B": "${A}"}])
        self.assertEqual(ctx.exception.path, ("A", "B", "A"))

    def test_cycle_via_default(self) -> None:
        with self.assertRaises(EnvCycleError):
            expand_template("${A}", [{"A": "${B:-x}", "B": "${A}"}])

    def test_expand_cycle(self) -> None:
        with self.assertRaises(EnvCycleError):
            expand_template("${A}", [{"A": "${A}"}])

    def test_self_default_without_value_is_not_cycle(self) -> None:
        self.assertEqual(expand_template("${A:-fallback}", [{}]).text, "fallback")


class TestValidation(unittest.TestCase):
    def test_template_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            expand_template(None, [])  # type: ignore[arg-type]

    def test_layers_must_be_sequence_of_mappings(self) -> None:
        for layers in ({"A": "1"}, "A=1", [["A", "1"]], [None]):
            with self.subTest(layers=layers), self.assertRaises(TypeError):
                resolve_env(layers)  # type: ignore[arg-type]

    def test_layer_keys_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{1: "x"}])  # type: ignore[dict-item]

    def test_layer_values_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": 1}])  # type: ignore[dict-item]

    def test_invalid_layer_names(self) -> None:
        for name in ("", "1A", "A-B", "A B"):
            with self.subTest(name=name), self.assertRaises(EnvTemplateError):
                resolve_env([{name: "x"}])

    def test_unterminated_reference(self) -> None:
        with self.assertRaises(EnvTemplateError):
            expand_template("${A", [])

    def test_unterminated_default(self) -> None:
        with self.assertRaises(EnvTemplateError):
            expand_template("${A:-${B}", [])

    def test_malformed_reference_names(self) -> None:
        for template in ("${}", "${1A}", "${A B}", "${A:B}", "${-x}"):
            with self.subTest(template=template), self.assertRaises(EnvTemplateError):
                expand_template(template, [])

    def test_bare_dollar_brace_is_error(self) -> None:
        with self.assertRaises(EnvTemplateError):
            expand_template("${", [])

    def test_lone_dollar_is_literal(self) -> None:
        self.assertEqual(expand_template("a$").text, "a$")
        self.assertEqual(expand_template("$ x").text, "$ x")

    def test_depth_limit(self) -> None:
        template = "${A:-" * (mod.MAX_DEPTH + 2) + "x" + "}" * (mod.MAX_DEPTH + 2)
        with self.assertRaises(EnvTemplateError):
            expand_template(template, [])


if __name__ == "__main__":
    unittest.main()
