import dataclasses
import unittest

from repo_ready.d28f_env_resolve_066 import (
    DEFAULT_MAX_DEPTH,
    EnvCycleError,
    EnvMissingKeyError,
    EnvResolution,
    EnvResolveError,
    EnvTemplateError,
    resolve_env_template,
)


def resolve(template, *layers, **kwargs):
    return resolve_env_template(template, list(layers), **kwargs)


class TestHappyPath(unittest.TestCase):
    def test_plain_text_without_references(self):
        result = resolve("hello world")
        self.assertEqual(result, EnvResolution("hello world", (), ()))

    def test_simple_reference(self):
        self.assertEqual(resolve("${A}", {"A": "1"}).value, "1")

    def test_default_used_when_missing(self):
        result = resolve("${A:-fallback}", {})
        self.assertEqual(result.value, "fallback")
        self.assertEqual(result.defaulted, ("A",))

    def test_default_not_used_when_defined(self):
        result = resolve("${A:-fallback}", {"A": "real"})
        self.assertEqual(result.value, "real")
        self.assertEqual(result.defaulted, ())

    def test_empty_value_falls_back_to_default(self):
        self.assertEqual(resolve("${A:-d}", {"A": ""}).value, "d")

    def test_empty_value_without_default_is_kept(self):
        self.assertEqual(resolve("[${A}]", {"A": ""}).value, "[]")

    def test_empty_default_is_allowed(self):
        self.assertEqual(resolve("[${A:-}]", {}).value, "[]")

    def test_multiple_references_in_one_template(self):
        result = resolve("${A}:${B:-2}", {"A": "1"})
        self.assertEqual(result.value, "1:2")
        self.assertEqual(result.referenced, ("A", "B"))

    def test_first_layer_wins(self):
        result = resolve("${A}", {"A": "high"}, {"A": "low", "B": "x"})
        self.assertEqual(result.value, "high")

    def test_lower_layer_used_when_higher_missing(self):
        result = resolve("${B}", {"A": "1"}, {"B": "low"})
        self.assertEqual(result.value, "low")

    def test_layered_value_references_other_name(self):
        result = resolve("${URL}", {"URL": "http://${HOST}:${PORT:-80}"}, {"HOST": "h"})
        self.assertEqual(result.value, "http://h:80")
        self.assertEqual(result.referenced, ("HOST", "PORT", "URL"))

    def test_nested_default_expanded_when_used(self):
        result = resolve("${A:-${B:-deep}}", {})
        self.assertEqual(result.value, "deep")
        self.assertEqual(result.referenced, ("A", "B"))

    def test_default_not_expanded_when_unused(self):
        # The default references a missing name, but it is never consulted.
        result = resolve("${A:-${MISSING}}", {"A": "ok"})
        self.assertEqual(result.value, "ok")
        self.assertEqual(result.referenced, ("A",))

    def test_lone_dollar_is_literal(self):
        self.assertEqual(resolve("cost $5 and $ $$", {}).value, "cost $5 and $ $$")

    def test_no_layers_with_default_only(self):
        self.assertEqual(resolve("${A:-x}").value, "x")

    def test_referenced_and_defaulted_are_sorted_unique(self):
        result = resolve("${Z:-1}${A:-2}${Z:-3}${M}", {"M": "m"})
        self.assertEqual(result.referenced, ("A", "M", "Z"))
        self.assertEqual(result.defaulted, ("A", "Z"))

    def test_result_is_frozen_dataclass(self):
        result = resolve("x")
        self.assertTrue(dataclasses.is_dataclass(result))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.value = "y"

    def test_tuple_of_layers_accepted(self):
        self.assertEqual(resolve_env_template("${A}", ({"A": "t"},)).value, "t")

    def test_deterministic_repeated_calls(self):
        layers = [{"A": "${B}"}, {"B": "x"}]
        self.assertEqual(resolve_env_template("${A}", layers), resolve_env_template("${A}", layers))

    def test_default_max_depth_constant(self):
        self.assertEqual(DEFAULT_MAX_DEPTH, 32)


class TestBoundaries(unittest.TestCase):
    def test_chain_exactly_at_max_depth_succeeds(self):
        layers = [{"A": "${B}", "B": "ok"}]
        self.assertEqual(resolve_env_template("${A}", layers, max_depth=2).value, "ok")

    def test_chain_beyond_max_depth_fails(self):
        layers = [{"A": "${B}", "B": "${C}", "C": "ok"}]
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env_template("${A}", layers, max_depth=2)
        self.assertIn("max_depth=2", str(ctx.exception))

    def test_max_depth_one_allows_single_reference(self):
        self.assertEqual(resolve_env_template("${A}", [{"A": "v"}], max_depth=1).value, "v")

    def test_empty_template(self):
        self.assertEqual(resolve("").value, "")

    def test_reference_at_very_end_and_start(self):
        self.assertEqual(resolve("${A}${B}", {"A": "a", "B": "b"}).value, "ab")

    def test_long_name_accepted(self):
        name = "A" * 200
        self.assertEqual(resolve("${" + name + "}", {name: "x"}).value, "x")

    def test_underscore_leading_name(self):
        self.assertEqual(resolve("${_X1}", {"_X1": "u"}).value, "u")


class TestCycles(unittest.TestCase):
    def test_two_name_cycle(self):
        with self.assertRaises(EnvCycleError) as ctx:
            resolve("${A}", {"A": "${B}"}, {"B": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_self_reference(self):
        with self.assertRaises(EnvCycleError) as ctx:
            resolve("${A}", {"A": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_self_reference_in_layered_value_with_default_is_cycle(self):
        with self.assertRaises(EnvCycleError) as ctx:
            resolve("${A}", {"A": "${A:-x}"})
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_default_referencing_same_name_is_not_a_cycle(self):
        # Defaults are expanded outside the name's own value, as in the shell.
        self.assertEqual(resolve("${A:-${A}}", {"A": ""}).value, "")

    def test_cycle_tail_is_reported_without_prefix(self):
        layers = [{"TOP": "${X}", "X": "${Y}", "Y": "${X}"}]
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env_template("${TOP}", layers)
        self.assertEqual(ctx.exception.cycle, ("X", "Y", "X"))

    def test_cycle_error_is_resolve_error(self):
        with self.assertRaises(EnvResolveError):
            resolve("${A}", {"A": "${A}"})

    def test_repeated_non_cyclic_reference_is_not_a_cycle(self):
        layers = [{"A": "${C}-${C}", "C": "c"}]
        self.assertEqual(resolve_env_template("${A}", layers).value, "c-c")


class TestMissingKeys(unittest.TestCase):
    def test_missing_key_without_default(self):
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve("${NOPE}", {"A": "1"})
        self.assertEqual(ctx.exception.key, "NOPE")
        self.assertEqual(ctx.exception.chain, ())
        self.assertIn("'NOPE'", str(ctx.exception))

    def test_missing_key_reports_reference_chain(self):
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve("${A}", {"A": "${B}-${C}"}, {"B": "b"})
        self.assertEqual(ctx.exception.key, "C")
        self.assertEqual(ctx.exception.chain, ("A",))
        self.assertIn("A", str(ctx.exception))

    def test_missing_key_in_nested_chain_reports_full_chain(self):
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve("${A}", {"A": "${B}"}, {"B": "${C}"})
        self.assertEqual(ctx.exception.chain, ("A", "B"))

    def test_missing_key_is_resolve_error(self):
        with self.assertRaises(EnvResolveError):
            resolve("${X}")

    def test_default_satisfies_missing_key(self):
        self.assertEqual(resolve("${X:-y}", {}).value, "y")


class TestMalformedTemplates(unittest.TestCase):
    def assert_template_error(self, template):
        with self.assertRaises(EnvTemplateError) as ctx:
            resolve(template, {})
        self.assertIsInstance(ctx.exception, EnvResolveError)
        return ctx.exception

    def test_unterminated_reference(self):
        self.assert_template_error("${A")

    def test_unterminated_default(self):
        self.assert_template_error("${A:-x")

    def test_empty_name(self):
        self.assert_template_error("${}")

    def test_name_starting_with_digit(self):
        self.assert_template_error("${1A}")

    def test_name_with_invalid_character(self):
        self.assert_template_error("${A-B}")

    def test_unsupported_operator(self):
        self.assert_template_error("${A:=x}")

    def test_unsupported_plain_dash_default(self):
        self.assert_template_error("${A-x}")

    def test_error_position_is_offset_of_reference(self):
        err = self.assert_template_error("abc ${A")
        self.assertEqual(err.position, 4)

    def test_malformed_inner_reference_in_default_is_reported(self):
        self.assert_template_error("${A:-${B}")

    def test_malformed_reference_in_used_default_is_rejected(self):
        self.assert_template_error("${A:-${1}}")


class TestInvalidArguments(unittest.TestCase):
    def test_template_must_be_string(self):
        for bad in (None, 1, b"${A}", ["${A}"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env_template(bad, [{}])

    def test_layers_must_be_sequence_not_mapping(self):
        with self.assertRaises(TypeError):
            resolve_env_template("x", {"A": "1"})

    def test_layers_must_not_be_string(self):
        with self.assertRaises(TypeError):
            resolve_env_template("x", "A=1")

    def test_layers_must_not_be_none(self):
        with self.assertRaises(TypeError):
            resolve_env_template("x", None)

    def test_layer_must_be_mapping(self):
        with self.assertRaises(TypeError):
            resolve_env_template("x", [{}, ["A", "1"]])

    def test_layer_key_must_be_string(self):
        with self.assertRaises(TypeError):
            resolve_env_template("x", [{1: "v"}])

    def test_layer_value_must_be_string(self):
        for bad in (1, None, ["v"], b"v", True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env_template("x", [{"A": bad}])

    def test_invalid_name_in_unused_layer_record_is_rejected(self):
        # The record cannot change the result, but it is still validated.
        with self.assertRaises(EnvTemplateError):
            resolve_env_template("${A}", [{"A": "1"}, {"bad-name": "2"}])

    def test_empty_string_key_rejected(self):
        with self.assertRaises(EnvTemplateError):
            resolve_env_template("x", [{"": "v"}])

    def test_max_depth_must_be_int(self):
        for bad in (None, 2.0, "3", True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env_template("x", [{}], max_depth=bad)

    def test_max_depth_must_be_positive(self):
        for bad in (0, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve_env_template("x", [{}], max_depth=bad)

    def test_invalid_layer_checked_even_for_plain_text(self):
        with self.assertRaises(TypeError):
            resolve_env_template("plain", [{"A": 5}])

    def test_resolve_error_is_value_error(self):
        self.assertTrue(issubclass(EnvResolveError, ValueError))


class TestErrorAttributes(unittest.TestCase):
    def test_template_error_position_none_for_bad_record(self):
        with self.assertRaises(EnvTemplateError) as ctx:
            resolve_env_template("x", [{"bad name": "v"}])
        self.assertIsNone(ctx.exception.position)


if __name__ == "__main__":
    unittest.main()
