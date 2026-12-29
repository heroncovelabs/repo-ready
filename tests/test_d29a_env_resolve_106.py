"""Unit tests for repo_ready.d29a_env_resolve_106."""

from __future__ import annotations

import dataclasses
import unittest
from collections import OrderedDict

from repo_ready.d29a_env_resolve_106 import (
    DEFAULT_MAX_DEPTH,
    CyclicReferenceError,
    DepthLimitError,
    EnvResolution,
    EnvResolveError,
    MalformedTemplateError,
    MissingEnvKeyError,
    is_valid_env_name,
    resolve_env_template,
)


class _Base(unittest.TestCase):
    def resolve(self, template, layers=(), **kwargs):
        return resolve_env_template(template, layers, **kwargs)

    def value(self, template, layers=()):
        return resolve_env_template(template, layers).value


class TestHappyPaths(_Base):
    def test_plain_text_passes_through(self) -> None:
        self.assertEqual(self.value("hello world"), "hello world")

    def test_simple_reference(self) -> None:
        self.assertEqual(self.value("x=${A}", [{"A": "1"}]), "x=1")

    def test_default_used_when_unset(self) -> None:
        self.assertEqual(self.value("${A:-fallback}"), "fallback")

    def test_value_wins_over_default(self) -> None:
        self.assertEqual(self.value("${A:-fallback}", [{"A": "set"}]), "set")

    def test_empty_value_falls_back_to_default(self) -> None:
        self.assertEqual(self.value("${A:-fallback}", [{"A": ""}]), "fallback")

    def test_empty_default_is_allowed(self) -> None:
        self.assertEqual(self.value("[${A:-}]"), "[]")

    def test_later_layer_overrides_earlier(self) -> None:
        layers = [{"A": "first", "B": "b"}, {"A": "second"}]
        self.assertEqual(self.value("${A}-${B}", layers), "second-b")

    def test_empty_later_layer_value_is_not_an_override_for_default(self) -> None:
        layers = [{"A": "first"}, {"A": ""}]
        self.assertEqual(self.value("${A:-d}", layers), "d")

    def test_nested_value_is_expanded(self) -> None:
        layers = [{"A": "${B}/x", "B": "b"}]
        self.assertEqual(self.value("${A}", layers), "b/x")

    def test_nested_default_is_expanded(self) -> None:
        self.assertEqual(self.value("${A:-${B:-deep}}"), "deep")
        self.assertEqual(self.value("${A:-${B:-deep}}", [{"B": "b"}]), "b")

    def test_default_with_reference_to_set_variable(self) -> None:
        self.assertEqual(self.value("${A:-${B}}", [{"B": "bee"}]), "bee")

    def test_bare_dollar_and_stray_brace_are_literal(self) -> None:
        self.assertEqual(self.value("$A and } and $ {A}"), "$A and } and $ {A}")

    def test_same_variable_used_twice(self) -> None:
        self.assertEqual(self.value("${A}${A}", [{"A": "z"}]), "zz")

    def test_referenced_and_defaulted_are_reported(self) -> None:
        result = self.resolve("${B}${A:-x}${C:-${D}}", [{"B": "b", "D": "d"}])
        self.assertEqual(result, EnvResolution("bxd", ("B", "D"), ("A", "C")))

    def test_empty_layer_value_without_default_is_referenced_not_missing(self) -> None:
        result = self.resolve("[${A}]", [{"A": ""}])
        self.assertEqual(result.value, "[]")
        self.assertEqual(result.referenced, ("A",))

    def test_no_layers_argument_uses_default_parameter(self) -> None:
        self.assertEqual(resolve_env_template("${A:-z}").value, "z")

    def test_tuple_of_layers_accepted(self) -> None:
        self.assertEqual(self.value("${A}", ({"A": "t"},)), "t")

    def test_mapping_subclass_layer_accepted(self) -> None:
        self.assertEqual(self.value("${A}", [OrderedDict(A="o")]), "o")

    def test_result_is_frozen(self) -> None:
        result = self.resolve("x")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.value = "y"  # type: ignore[misc]

    def test_is_valid_env_name(self) -> None:
        self.assertTrue(is_valid_env_name("A"))
        self.assertTrue(is_valid_env_name("_a1_B"))
        self.assertFalse(is_valid_env_name("1A"))
        self.assertFalse(is_valid_env_name("A-B"))
        self.assertFalse(is_valid_env_name(""))
        self.assertFalse(is_valid_env_name(None))
        self.assertFalse(is_valid_env_name(["A"]))


class TestEdgeCases(_Base):
    def test_empty_template(self) -> None:
        self.assertEqual(self.resolve(""), EnvResolution("", (), ()))

    def test_empty_layers_and_empty_mapping(self) -> None:
        self.assertEqual(self.value("abc", []), "abc")
        self.assertEqual(self.value("abc", [{}]), "abc")

    def test_default_parameter_boundary_depth_one(self) -> None:
        self.assertEqual(self.value("${A:-x}"), "x")
        with self.assertRaises(DepthLimitError):
            self.resolve("${A:-${B:-x}}", max_depth=1)

    def test_depth_exactly_at_limit_is_allowed(self) -> None:
        # Top level is depth 0; one nested default is depth 1.
        self.assertEqual(self.resolve("${A:-x}", max_depth=1).value, "x")

    def test_default_max_depth_constant(self) -> None:
        self.assertEqual(DEFAULT_MAX_DEPTH, 64)

    def test_deep_chain_hits_depth_limit(self) -> None:
        layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(10)}, {"V10": "end"}]
        self.assertEqual(self.value("${V0}", layers), "end")
        with self.assertRaises(DepthLimitError) as ctx:
            self.resolve("${V0}", layers, max_depth=5)
        self.assertEqual(ctx.exception.limit, 5)

    def test_value_containing_literal_dollar(self) -> None:
        self.assertEqual(self.value("${A}", [{"A": "$HOME $ } {"}]), "$HOME $ } {")

    def test_unicode_value(self) -> None:
        self.assertEqual(self.value("${A}", [{"A": "héllo ✓"}]), "héllo ✓")

    def test_value_with_newline_and_empty_name_free_text(self) -> None:
        self.assertEqual(self.value("${A}", [{"A": "a\nb"}]), "a\nb")

    def test_default_containing_brace_text(self) -> None:
        self.assertEqual(self.value("${A:-{x}}"), "{x}")

    def test_default_with_stray_closing_braces_inside_nesting(self) -> None:
        self.assertEqual(self.value("${A:-${B:-q}}}"), "q}")


class TestCycles(_Base):
    def test_self_reference(self) -> None:
        with self.assertRaises(CyclicReferenceError) as ctx:
            self.resolve("${A}", [{"A": "${A}"}])
        self.assertEqual(ctx.exception.chain, ("A", "A"))

    def test_two_step_cycle_reports_chain(self) -> None:
        layers = [{"A": "${B}", "B": "${A}"}]
        with self.assertRaises(CyclicReferenceError) as ctx:
            self.resolve("${A}", layers)
        self.assertEqual(ctx.exception.chain, ("A", "B", "A"))

    def test_cycle_not_at_root(self) -> None:
        layers = [{"A": "${B}", "B": "${C}", "C": "${B}"}]
        with self.assertRaises(CyclicReferenceError) as ctx:
            self.resolve("<${A}>", layers)
        self.assertEqual(ctx.exception.chain, ("B", "C", "B"))

    def test_cycle_through_default_of_set_variable(self) -> None:
        layers = [{"A": "${B:-${A}}"}]
        with self.assertRaises(CyclicReferenceError):
            self.resolve("${A}", layers)

    def test_cycle_error_is_env_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            self.resolve("${A}", [{"A": "${A}"}])

    def test_repeated_non_cyclic_reference_is_not_a_cycle(self) -> None:
        layers = [{"A": "${C}", "B": "${C}", "C": "c"}]
        self.assertEqual(self.value("${A}${B}", layers), "cc")


class TestMissingKeys(_Base):
    def test_single_missing_key(self) -> None:
        with self.assertRaises(MissingEnvKeyError) as ctx:
            self.resolve("${A}")
        self.assertEqual(ctx.exception.keys, ("A",))

    def test_missing_keys_sorted_and_unique(self) -> None:
        with self.assertRaises(MissingEnvKeyError) as ctx:
            self.resolve("${Z}${M}${Z}${B}", [{"M": "m"}])
        self.assertEqual(ctx.exception.keys, ("B", "Z"))

    def test_missing_message_names_keys(self) -> None:
        with self.assertRaises(MissingEnvKeyError) as ctx:
            self.resolve("${B}${A}")
        self.assertIn("A, B", str(ctx.exception))

    def test_missing_inside_default_is_reported(self) -> None:
        with self.assertRaises(MissingEnvKeyError) as ctx:
            self.resolve("${A:-${B}}")
        self.assertEqual(ctx.exception.keys, ("B",))

    def test_missing_inside_value_is_reported(self) -> None:
        with self.assertRaises(MissingEnvKeyError) as ctx:
            self.resolve("${A}", [{"A": "${B}"}])
        self.assertEqual(ctx.exception.keys, ("B",))

    def test_default_suppresses_missing(self) -> None:
        self.assertEqual(self.value("${A:-x}"), "x")


class TestMalformedTemplates(_Base):
    def assertMalformed(self, template: str, offset: int | None = None) -> None:
        with self.assertRaises(MalformedTemplateError) as ctx:
            self.resolve(template)
        if offset is not None:
            self.assertEqual(ctx.exception.offset, offset)

    def test_unterminated_reference(self) -> None:
        self.assertMalformed("${A", 0)

    def test_unterminated_default(self) -> None:
        self.assertMalformed("x${A:-abc", 1)

    def test_unterminated_nested_default(self) -> None:
        self.assertMalformed("${A:-${B:-c}")

    def test_empty_name(self) -> None:
        self.assertMalformed("${}")

    def test_name_starting_with_digit(self) -> None:
        self.assertMalformed("${1A}")

    def test_invalid_name_character(self) -> None:
        self.assertMalformed("${A-B}")

    def test_dash_default_without_colon_not_supported(self) -> None:
        self.assertMalformed("${A-b}")

    def test_colon_without_dash(self) -> None:
        self.assertMalformed("${A:}")

    def test_malformed_is_env_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            self.resolve("${")

    def test_malformed_inside_value(self) -> None:
        with self.assertRaises(MalformedTemplateError):
            self.resolve("${A}", [{"A": "${"}])


class TestInvalidInput(_Base):
    def test_template_must_be_str(self) -> None:
        for bad in (None, b"${A}", 1, ["${A}"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env_template(bad)  # type: ignore[arg-type]

    def test_layers_must_be_list_or_tuple(self) -> None:
        for bad in ({"A": "x"}, None, "A", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env_template("x", bad)  # type: ignore[arg-type]

    def test_layer_must_be_mapping(self) -> None:
        for bad in ([("A", "x")], "A=x", None, 5):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env_template("x", [bad])  # type: ignore[list-item]

    def test_layer_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("x", [{1: "a"}])  # type: ignore[dict-item]

    def test_layer_key_must_be_valid_name(self) -> None:
        for bad in ("", "1A", "A-B", "A B"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve_env_template("x", [{bad: "a"}])

    def test_layer_value_must_be_str(self) -> None:
        for bad in (None, 1, ["a"], b"a", True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env_template("x", [{"A": bad}])  # type: ignore[dict-item]

    def test_invalid_record_rejected_even_if_unreferenced(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("plain", [{"A": "ok", "B": None}])  # type: ignore[dict-item]

    def test_max_depth_must_be_int(self) -> None:
        for bad in (True, 2.0, "3", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env_template("x", max_depth=bad)  # type: ignore[arg-type]

    def test_max_depth_must_be_positive(self) -> None:
        for bad in (0, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve_env_template("x", max_depth=bad)

    def test_huge_integer_max_depth_is_accepted(self) -> None:
        self.assertEqual(self.resolve("x", max_depth=10**30).value, "x")


class TestDeterminism(_Base):
    def test_repeated_runs_identical(self) -> None:
        layers = [{"B": "${C:-c}", "A": "a", "Z": "z"}, {"A": "a2"}]
        template = "${Q:-${B}}${A}${Z:-n}"
        first = self.resolve(template, layers)
        for _ in range(5):
            self.assertEqual(self.resolve(template, layers), first)

    def test_reported_names_independent_of_layer_order_within_layer(self) -> None:
        one = self.resolve("${M}${Z}", [{"Z": "1", "M": "2"}])
        two = self.resolve("${M}${Z}", [{"M": "2", "Z": "1"}])
        self.assertEqual(one, two)
        self.assertEqual(one.referenced, ("M", "Z"))

    def test_missing_key_order_is_sorted(self) -> None:
        with self.assertRaises(MissingEnvKeyError) as first:
            self.resolve("${C}${B}${A}")
        with self.assertRaises(MissingEnvKeyError) as second:
            self.resolve("${A}${C}${B}")
        self.assertEqual(first.exception.keys, second.exception.keys)


if __name__ == "__main__":
    unittest.main()
