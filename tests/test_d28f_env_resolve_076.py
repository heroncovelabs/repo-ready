import unittest
from types import MappingProxyType

from repo_ready.d28f_env_resolve_076 import (
    CycleError,
    EnvResolveError,
    MissingVariable,
    MissingVariableError,
    Resolution,
    TemplateSyntaxError,
    resolve_env,
)


class ResolveHappyPathTests(unittest.TestCase):
    def test_empty_layers(self):
        self.assertEqual(resolve_env([]), Resolution(values={}, sources={}))
        self.assertEqual(resolve_env([{}, {}]).values, {})

    def test_plain_values_pass_through(self):
        result = resolve_env([{"A": "one", "B": ""}])
        self.assertEqual(result.values, {"A": "one", "B": ""})
        self.assertEqual(result.missing, ())

    def test_later_layer_overrides_and_sources(self):
        result = resolve_env([{"A": "base", "B": "keep"}, {"A": "override"}, {"C": "x"}])
        self.assertEqual(result.values, {"A": "override", "B": "keep", "C": "x"})
        self.assertEqual(result.sources, {"A": 1, "B": 0, "C": 2})

    def test_references_resolve_across_layers(self):
        result = resolve_env([{"HOST": "localhost", "URL": "http://${HOST}:${PORT}/"}, {"PORT": "8080"}])
        self.assertEqual(result.values["URL"], "http://localhost:8080/")

    def test_override_applies_before_expansion(self):
        result = resolve_env([{"HOST": "a", "URL": "${HOST}"}, {"HOST": "b"}])
        self.assertEqual(result.values["URL"], "b")

    def test_chained_references(self):
        result = resolve_env([{"A": "${B}-a", "B": "${C}-b", "C": "c"}])
        self.assertEqual(result.values, {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_default_used_when_undefined(self):
        result = resolve_env([{"PORT": "${APP_PORT:-8000}"}])
        self.assertEqual(result.values["PORT"], "8000")
        self.assertEqual(result.missing, ())

    def test_default_used_when_empty(self):
        result = resolve_env([{"EMPTY": "", "X": "${EMPTY:-fallback}"}])
        self.assertEqual(result.values["X"], "fallback")

    def test_default_ignored_when_set(self):
        result = resolve_env([{"SET": "value", "X": "${SET:-fallback}"}])
        self.assertEqual(result.values["X"], "value")

    def test_empty_default(self):
        result = resolve_env([{"X": "[${NOPE:-}]"}])
        self.assertEqual(result.values["X"], "[]")

    def test_nested_default_references(self):
        result = resolve_env([{"BASE": "/srv", "DIR": "${DATA_DIR:-${BASE}/data}"}])
        self.assertEqual(result.values["DIR"], "/srv/data")

    def test_nested_default_chain(self):
        result = resolve_env([{"X": "${A:-${B:-deep}}"}])
        self.assertEqual(result.values["X"], "deep")

    def test_default_text_may_contain_special_characters(self):
        result = resolve_env([{"X": "${NOPE:-a:-b {c $d}"}])
        self.assertEqual(result.values["X"], "a:-b {c $d")

    def test_dollar_escape_and_literal_dollars(self):
        result = resolve_env([{"A": "v", "X": "$$${A} cost $5 $A $"}])
        self.assertEqual(result.values["X"], "$v cost $5 $A $")

    def test_escaped_reference_is_not_expanded(self):
        result = resolve_env([{"X": "$${UNDEFINED}"}])
        self.assertEqual(result.values["X"], "${UNDEFINED}")

    def test_unused_default_is_not_evaluated(self):
        result = resolve_env([{"A": "set", "X": "${A:-${MISSING}}"}])
        self.assertEqual(result.values["X"], "set")
        self.assertEqual(result.missing, ())

    def test_accepts_mapping_types_and_tuple_layers(self):
        result = resolve_env((MappingProxyType({"A": "1"}), {"B": "${A}"}))
        self.assertEqual(result.values, {"A": "1", "B": "1"})


class OrderingTests(unittest.TestCase):
    def test_output_keys_sorted(self):
        result = resolve_env([{"Z": "${A}", "M": "m", "A": "a"}])
        self.assertEqual(list(result.values), ["A", "M", "Z"])
        self.assertEqual(list(result.sources), ["A", "M", "Z"])

    def test_result_independent_of_insertion_order(self):
        first = resolve_env([{"A": "${B}", "B": "${C:-c}", "C": ""}], strict=False)
        second = resolve_env([{"C": "", "B": "${C:-c}", "A": "${B}"}], strict=False)
        self.assertEqual(first, second)

    def test_missing_sorted_and_deduplicated(self):
        result = resolve_env([{"Z": "${Q}${P}", "A": "${Q}${Q}"}], strict=False)
        self.assertEqual(
            result.missing,
            (MissingVariable("P", "Z"), MissingVariable("Q", "A"), MissingVariable("Q", "Z")),
        )

    def test_cycle_report_is_deterministic(self):
        for layer in ({"B": "${A}", "A": "${B}"}, {"A": "${B}", "B": "${A}"}):
            with self.assertRaises(CycleError) as ctx:
                resolve_env([layer])
            self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))


class CycleTests(unittest.TestCase):
    def test_self_reference(self):
        with self.assertRaises(CycleError) as ctx:
            resolve_env([{"PATH": "${PATH}:/bin"}])
        self.assertEqual(ctx.exception.cycle, ("PATH", "PATH"))
        self.assertIn("PATH -> PATH", str(ctx.exception))

    def test_long_cycle_excludes_entry_path(self):
        with self.assertRaises(CycleError) as ctx:
            resolve_env([{"A": "${B}", "B": "${C}", "C": "${D}", "D": "${B}"}])
        self.assertEqual(ctx.exception.cycle, ("B", "C", "D", "B"))

    def test_cycle_through_used_default(self):
        with self.assertRaises(CycleError):
            resolve_env([{"A": "${NOPE:-${B}}", "B": "${A}"}])

    def test_cycle_through_empty_value_default(self):
        with self.assertRaises(CycleError):
            resolve_env([{"A": "", "B": "${A:-${B}}"}])

    def test_cycle_is_env_resolve_error(self):
        with self.assertRaises(EnvResolveError):
            resolve_env([{"A": "${A}"}])

    def test_diamond_is_not_a_cycle(self):
        result = resolve_env([{"A": "${B}${C}", "B": "${D}", "C": "${D}", "D": "d"}])
        self.assertEqual(result.values["A"], "dd")


class MissingTests(unittest.TestCase):
    def test_strict_raises_with_diagnostics(self):
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env([{"URL": "${HOST}:${PORT}", "OTHER": "${HOST}"}])
        self.assertEqual(
            ctx.exception.missing,
            (
                MissingVariable("HOST", "OTHER"),
                MissingVariable("HOST", "URL"),
                MissingVariable("PORT", "URL"),
            ),
        )
        self.assertIn("HOST (referenced by OTHER)", str(ctx.exception))

    def test_non_strict_substitutes_empty(self):
        result = resolve_env([{"URL": "http://${HOST}/"}], strict=False)
        self.assertEqual(result.values["URL"], "http:///")
        self.assertEqual(result.missing, (MissingVariable("HOST", "URL"),))

    def test_missing_inside_default_attributed_to_owner(self):
        result = resolve_env([{"X": "${A:-${B}}"}], strict=False)
        self.assertEqual(result.missing, (MissingVariable("B", "X"),))

    def test_defined_empty_is_not_missing(self):
        result = resolve_env([{"E": "", "X": "${E}"}])
        self.assertEqual(result.values["X"], "")
        self.assertEqual(result.missing, ())

    def test_names_are_case_sensitive(self):
        result = resolve_env([{"home": "x", "X": "${HOME}"}], strict=False)
        self.assertEqual(result.missing, (MissingVariable("HOME", "X"),))


class SyntaxErrorTests(unittest.TestCase):
    def assert_syntax_error(self, template, position):
        with self.assertRaises(TemplateSyntaxError) as ctx:
            resolve_env([{"KEY": template}])
        self.assertEqual(ctx.exception.key, "KEY")
        self.assertEqual(ctx.exception.position, position)
        return ctx.exception

    def test_empty_name(self):
        self.assert_syntax_error("${}", 0)

    def test_invalid_name_start(self):
        self.assert_syntax_error("ab${1X}", 2)

    def test_unterminated_reference(self):
        error = self.assert_syntax_error("${HOME", 0)
        self.assertIn("unterminated reference", str(error))

    def test_bare_open_brace(self):
        self.assert_syntax_error("x${", 1)

    def test_unterminated_default(self):
        error = self.assert_syntax_error("${A:-oops", 9)
        self.assertIn("unterminated default", str(error))

    def test_unsupported_operator(self):
        error = self.assert_syntax_error("${A-x}", 3)
        self.assertIn("'-'", str(error))

    def test_syntax_error_in_unused_default_still_raised(self):
        with self.assertRaises(TemplateSyntaxError):
            resolve_env([{"A": "v", "X": "${A:-${}}"}])

    def test_syntax_error_is_value_error(self):
        with self.assertRaises(ValueError):
            resolve_env([{"KEY": "${"}])


class ValidationTests(unittest.TestCase):
    def test_layers_must_be_sequence(self):
        for bad in ({"A": "1"}, "A=1", b"A=1", None, 5, {"A", "B"}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env(bad)

    def test_layer_must_be_mapping(self):
        with self.assertRaises(TypeError) as ctx:
            resolve_env([{"A": "1"}, [("B", "2")]])
        self.assertIn("layer 1", str(ctx.exception))

    def test_non_string_key(self):
        with self.assertRaises(TypeError):
            resolve_env([{1: "x"}])

    def test_non_string_value(self):
        for bad in (1, None, b"x", ["x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env([{"A": bad}])

    def test_invalid_names(self):
        for bad in ("", "1A", "A-B", "A B", "A.B", "Ä"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve_env([{bad: "x"}])

    def test_boundary_names_accepted(self):
        result = resolve_env([{"_": "u", "a": "l", "A_1": "${_}${a}"}])
        self.assertEqual(result.values["A_1"], "ul")

    def test_strict_must_be_bool(self):
        with self.assertRaises(TypeError):
            resolve_env([], strict=1)

    def test_results_are_frozen(self):
        result = resolve_env([{"A": "1"}])
        with self.assertRaises(AttributeError):
            result.values = {}


if __name__ == "__main__":
    unittest.main()
