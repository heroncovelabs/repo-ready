import unittest
from collections import OrderedDict
from dataclasses import FrozenInstanceError

from repo_ready.d29a_env_resolve_216 import (
    MAX_DEPTH,
    EnvCycleError,
    EnvEntry,
    EnvResolveError,
    MissingVariableError,
    resolve_env,
    resolve_template,
    variable_names,
)


class TestResolveTemplateHappyPaths(unittest.TestCase):
    def test_plain_text_is_returned_unchanged(self) -> None:
        self.assertEqual(resolve_template("hello world", [{}]), "hello world")

    def test_empty_template_gives_empty_string(self) -> None:
        self.assertEqual(resolve_template("", [{"A": "1"}]), "")

    def test_defined_variable_is_substituted(self) -> None:
        self.assertEqual(resolve_template("${A}", [{"A": "1"}]), "1")

    def test_default_used_when_unset(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", [{}]), "fallback")

    def test_defined_value_beats_default(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", [{"A": "real"}]), "real")

    def test_empty_value_uses_default_with_colon_dash(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", [{"A": ""}]), "fallback")

    def test_empty_default_is_allowed(self) -> None:
        self.assertEqual(resolve_template("x${A:-}y", [{}]), "xy")

    def test_plain_reference_to_empty_value_is_empty(self) -> None:
        self.assertEqual(resolve_template("[${A}]", [{"A": ""}]), "[]")

    def test_first_layer_wins(self) -> None:
        self.assertEqual(resolve_template("${A}", [{"A": "high"}, {"A": "low"}]), "high")

    def test_lower_layer_used_when_upper_lacks_key(self) -> None:
        self.assertEqual(resolve_template("${A}", [{}, {"A": "low"}]), "low")

    def test_nested_reference_in_value(self) -> None:
        layers = [{"A": "${B}/x", "B": "bee"}]
        self.assertEqual(resolve_template("${A}", layers), "bee/x")

    def test_reference_inside_default(self) -> None:
        self.assertEqual(resolve_template("${A:-${B:-deep}}", [{}]), "deep")
        self.assertEqual(resolve_template("${A:-${B:-deep}}", [{"B": "b"}]), "b")

    def test_default_containing_literal_text_and_dollar(self) -> None:
        self.assertEqual(resolve_template("${A:-a$b}", [{}]), "a$b")

    def test_dollar_without_brace_is_literal(self) -> None:
        self.assertEqual(resolve_template("cost $5 and $$", [{}]), "cost $5 and $$")

    def test_stray_closing_brace_is_literal(self) -> None:
        self.assertEqual(resolve_template("a}b", [{}]), "a}b")

    def test_no_layers_with_default_resolves(self) -> None:
        self.assertEqual(resolve_template("${A:-z}", []), "z")

    def test_mapping_types_other_than_dict_are_accepted(self) -> None:
        self.assertEqual(resolve_template("${A}", [OrderedDict(A="od")]), "od")

    def test_tuple_of_layers_is_accepted(self) -> None:
        self.assertEqual(resolve_template("${A}", ({"A": "t"},)), "t")

    def test_repeated_references_expand_each_time(self) -> None:
        self.assertEqual(resolve_template("${A}-${A}", [{"A": "q"}]), "q-q")

    def test_nesting_at_exact_limit_resolves(self) -> None:
        layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(MAX_DEPTH - 1)}]
        layers[0][f"V{MAX_DEPTH - 1}"] = "end"
        self.assertEqual(resolve_template("${V0}", layers), "end")


class TestResolveTemplateErrors(unittest.TestCase):
    def test_missing_variable_raises_with_name(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_template("${NOPE}", [{}])
        self.assertEqual(ctx.exception.name, "NOPE")
        self.assertEqual(ctx.exception.chain, ())
        self.assertIn("NOPE", str(ctx.exception))

    def test_missing_variable_reports_expansion_path(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_template("${A}", [{"A": "${B}"}])
        self.assertEqual(ctx.exception.name, "B")
        self.assertEqual(ctx.exception.chain, ("A",))
        self.assertIn("A -> B", str(ctx.exception))

    def test_missing_variable_is_an_env_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("${X}", [])

    def test_two_cycle_is_detected(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_template("${A}", [{"A": "${B}", "B": "${A}"}])
        self.assertEqual(ctx.exception.chain, ("A", "B", "A"))

    def test_self_reference_is_a_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_template("${A}", [{"A": "x${A}"}])
        self.assertEqual(ctx.exception.chain, ("A", "A"))

    def test_self_reference_with_default_is_still_a_cycle_when_defined(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_template("${A:-d}", [{"A": "${A:-d}"}])

    def test_self_reference_in_default_of_unset_name_is_missing_not_cycle(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_template("${A:-${A}}", [{}])
        self.assertEqual(ctx.exception.name, "A")

    def test_cycle_error_is_an_env_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("${A}", [{"A": "${A}"}])

    def test_unterminated_reference_raises(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("${A", [{}])

    def test_unterminated_default_raises(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("${A:-x", [{}])

    def test_unterminated_nested_default_raises(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("${A:-${B:-x}", [{}])

    def test_empty_reference_name_raises(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("${}", [{}])

    def test_name_starting_with_digit_raises(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("${1A}", [{}])

    def test_dash_without_colon_is_malformed(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("${A-x}", [{}])

    def test_bad_name_with_space_raises(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("${A B}", [{}])

    def test_malformed_value_in_layer_is_reported_with_name(self) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_template("${A}", [{"A": "${oops"}])
        self.assertIn("'A'", str(ctx.exception))

    def test_nesting_beyond_limit_raises(self) -> None:
        layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(MAX_DEPTH + 5)}]
        layers[0][f"V{MAX_DEPTH + 5}"] = "end"
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_template("${V0}", layers)
        self.assertNotIsInstance(ctx.exception, MissingVariableError)
        self.assertIn(str(MAX_DEPTH), str(ctx.exception))


class TestInputValidation(unittest.TestCase):
    def test_template_must_be_str(self) -> None:
        for bad in (None, 1, b"${A}", ["${A}"], True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_template(bad, [{}])  # type: ignore[arg-type]

    def test_layers_must_not_be_none(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", None)  # type: ignore[arg-type]

    def test_layers_must_not_be_a_string(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", "abc")  # type: ignore[arg-type]

    def test_layers_must_not_be_bytes(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", b"abc")  # type: ignore[arg-type]

    def test_layer_must_be_mapping(self) -> None:
        for bad in (["A"], ("A", "1"), None, 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_template("x", [bad])  # type: ignore[list-item]

    def test_layer_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [{1: "a"}])  # type: ignore[dict-item]

    def test_layer_key_must_be_valid_name(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("x", [{"BAD NAME": "a"}])

    def test_layer_value_must_be_str(self) -> None:
        for bad in (None, 1, ["a"], True, 1.5):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_template("x", [{"A": bad}])  # type: ignore[dict-item]

    def test_invalid_record_is_rejected_even_when_unused(self) -> None:
        # A bad record in a layer must fail even if the template never touches it.
        with self.assertRaises(TypeError):
            resolve_template("plain", [{"A": "ok"}, {"Z": 5}])  # type: ignore[dict-item]

    def test_unhashable_layer_value_is_type_error_not_crash(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("${A}", [{"A": ["x"]}])  # type: ignore[dict-item]

    def test_variable_names_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            variable_names(None)  # type: ignore[arg-type]

    def test_resolve_env_rejects_non_sequence(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "1"})  # type: ignore[arg-type]

    def test_resolve_env_rejects_bad_layer_record(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": 1}])  # type: ignore[dict-item]


class TestVariableNames(unittest.TestCase):
    def test_empty_template_has_no_names(self) -> None:
        self.assertEqual(variable_names(""), ())

    def test_literal_only_has_no_names(self) -> None:
        self.assertEqual(variable_names("abc"), ())

    def test_names_are_distinct_and_in_first_seen_order(self) -> None:
        self.assertEqual(variable_names("${B}${A}${B}"), ("B", "A"))

    def test_names_inside_defaults_are_included(self) -> None:
        self.assertEqual(variable_names("${A:-${C}x}${B}"), ("A", "C", "B"))

    def test_malformed_template_raises(self) -> None:
        with self.assertRaises(EnvResolveError):
            variable_names("${A")


class TestResolveEnv(unittest.TestCase):
    def test_no_layers_gives_empty_tuple(self) -> None:
        self.assertEqual(resolve_env([]), ())

    def test_empty_layer_gives_empty_tuple(self) -> None:
        self.assertEqual(resolve_env([{}]), ())

    def test_output_is_sorted_by_key(self) -> None:
        result = resolve_env([{"zeta": "1", "alpha": "2", "Mid": "3"}])
        self.assertEqual([e.key for e in result], ["Mid", "alpha", "zeta"])

    def test_entries_are_expanded(self) -> None:
        result = resolve_env([{"HOST": "${BASE:-localhost}:${PORT:-80}", "PORT": "8080"}])
        self.assertEqual(result, (EnvEntry("HOST", "localhost:8080"), EnvEntry("PORT", "8080")))

    def test_higher_layer_overrides_lower(self) -> None:
        result = resolve_env([{"A": "hi"}, {"A": "lo", "B": "${A}"}])
        self.assertEqual(result, (EnvEntry("A", "hi"), EnvEntry("B", "hi")))

    def test_key_defined_only_by_unused_layer_still_resolves(self) -> None:
        result = resolve_env([{}, {"K": "v"}])
        self.assertEqual(result, (EnvEntry("K", "v"),))

    def test_cycle_inside_any_entry_propagates(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env([{"OK": "1", "A": "${B}", "B": "${A}"}])

    def test_missing_reference_inside_entry_propagates(self) -> None:
        with self.assertRaises(MissingVariableError):
            resolve_env([{"A": "${NOT_THERE}"}])

    def test_result_is_deterministic(self) -> None:
        layers = [{"B": "${A}", "A": "x"}, {"C": "y"}]
        self.assertEqual(resolve_env(layers), resolve_env(layers))

    def test_entry_is_frozen(self) -> None:
        entry = EnvEntry("A", "1")
        with self.assertRaises(FrozenInstanceError):
            entry.value = "2"  # type: ignore[misc]

    def test_entry_equality_and_hash(self) -> None:
        self.assertEqual(EnvEntry("A", "1"), EnvEntry("A", "1"))
        self.assertEqual(len({EnvEntry("A", "1"), EnvEntry("A", "1")}), 1)


class TestBoundaries(unittest.TestCase):
    def test_long_value_resolves(self) -> None:
        big = "x" * 100_000
        self.assertEqual(resolve_template("${A}", [{"A": big}]), big)

    def test_many_layers(self) -> None:
        layers = [{} for _ in range(500)] + [{"A": "deep"}]
        self.assertEqual(resolve_template("${A}", layers), "deep")

    def test_unicode_value(self) -> None:
        self.assertEqual(resolve_template("${A}", [{"A": "héllo ✓"}]), "héllo ✓")

    def test_name_with_underscore_and_digits(self) -> None:
        self.assertEqual(resolve_template("${_A_1}", [{"_A_1": "ok"}]), "ok")


if __name__ == "__main__":
    unittest.main()
