"""Deterministic unit tests for repo_ready.d29a_env_resolve_146."""

from __future__ import annotations

import dataclasses
import unittest
from collections.abc import Mapping

from repo_ready.d29a_env_resolve_146 import (
    MAX_DEPTH,
    EnvCycleError,
    EnvMissingKeyError,
    EnvResolveError,
    Literal,
    Reference,
    TemplateSyntaxError,
    parse_template,
    resolve_template,
    resolve_templates,
)


class _Mapping(Mapping):  # type: ignore[type-arg]
    """Minimal read-only Mapping that is not a dict."""

    def __init__(self, data: dict[str, object]) -> None:
        self._data = data

    def __getitem__(self, key: str) -> object:
        return self._data[key]

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


class TestPlainText(unittest.TestCase):
    def test_empty_template_resolves_to_empty_string(self) -> None:
        self.assertEqual(resolve_template("", []), "")

    def test_literal_without_references_is_unchanged(self) -> None:
        self.assertEqual(resolve_template("plain text 123", []), "plain text 123")

    def test_bare_dollar_is_literal(self) -> None:
        self.assertEqual(resolve_template("$HOME $ $$ a$", []), "$HOME $ $$ a$")

    def test_lone_closing_brace_is_literal(self) -> None:
        self.assertEqual(resolve_template("a}b}", []), "a}b}")

    def test_parse_plain_text_is_single_literal(self) -> None:
        self.assertEqual(parse_template("abc"), (Literal("abc"),))

    def test_parse_empty_template_has_no_nodes(self) -> None:
        self.assertEqual(parse_template(""), ())


class TestSimpleReferences(unittest.TestCase):
    def test_reference_is_replaced_by_layer_value(self) -> None:
        self.assertEqual(resolve_template("x=${A}", [{"A": "1"}]), "x=1")

    def test_adjacent_references(self) -> None:
        self.assertEqual(resolve_template("${A}${B}", [{"A": "1", "B": "2"}]), "12")

    def test_reference_with_empty_layer_value_gives_empty(self) -> None:
        self.assertEqual(resolve_template("[${A}]", [{"A": ""}]), "[]")

    def test_parse_reference_without_default(self) -> None:
        self.assertEqual(parse_template("${A}"), (Reference("A", None),))

    def test_parse_reference_with_default(self) -> None:
        self.assertEqual(
            parse_template("${A:-x}"), (Reference("A", (Literal("x"),)),)
        )

    def test_name_may_start_with_underscore_and_contain_digits(self) -> None:
        self.assertEqual(resolve_template("${_a1_B2}", [{"_a1_B2": "ok"}]), "ok")

    def test_references_are_case_sensitive(self) -> None:
        with self.assertRaises(EnvMissingKeyError):
            resolve_template("${a}", [{"A": "1"}])


class TestDefaults(unittest.TestCase):
    def test_default_used_when_missing(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", []), "fallback")

    def test_default_ignored_when_present(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", [{"A": "set"}]), "set")

    def test_default_used_when_layer_value_is_empty(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", [{"A": ""}]), "fallback")

    def test_empty_default_is_allowed(self) -> None:
        self.assertEqual(resolve_template("<${A:-}>", []), "<>")

    def test_parse_empty_default_is_empty_tuple(self) -> None:
        self.assertEqual(parse_template("${A:-}"), (Reference("A", ()),))

    def test_default_may_contain_literal_dollar_and_colon(self) -> None:
        self.assertEqual(resolve_template("${A:-$5:x}", []), "$5:x")

    def test_default_may_contain_reference(self) -> None:
        self.assertEqual(resolve_template("${A:-${B}}", [{"B": "bee"}]), "bee")

    def test_nested_defaults(self) -> None:
        self.assertEqual(resolve_template("${A:-${B:-${C:-deep}}}", []), "deep")

    def test_nested_default_resolves_first_defined_level(self) -> None:
        self.assertEqual(
            resolve_template("${A:-${B:-${C:-deep}}}", [{"B": "mid"}]), "mid"
        )

    def test_default_with_closing_brace_inside_nested_ref(self) -> None:
        self.assertEqual(resolve_template("${A:-${B}x}", [{"B": "b"}]), "bx")

    def test_default_is_not_expanded_when_value_present(self) -> None:
        # The default references an undefined name; it must not be evaluated.
        self.assertEqual(resolve_template("${A:-${MISSING}}", [{"A": "ok"}]), "ok")


class TestLayers(unittest.TestCase):
    def test_first_layer_wins(self) -> None:
        self.assertEqual(
            resolve_template("${A}", [{"A": "high"}, {"A": "low"}]), "high"
        )

    def test_falls_through_to_later_layer(self) -> None:
        self.assertEqual(resolve_template("${A}-${B}", [{"A": "1"}, {"B": "2"}]), "1-2")

    def test_empty_first_layer_value_does_not_fall_through_without_default(self) -> None:
        self.assertEqual(resolve_template("[${A}]", [{"A": ""}, {"A": "low"}]), "[]")

    def test_empty_first_layer_value_uses_default_not_later_layer(self) -> None:
        self.assertEqual(
            resolve_template("${A:-d}", [{"A": ""}, {"A": "low"}]), "d"
        )

    def test_no_layers_uses_defaults(self) -> None:
        self.assertEqual(resolve_template("${A:-d}", []), "d")

    def test_tuple_of_layers_is_accepted(self) -> None:
        self.assertEqual(resolve_template("${A}", ({"A": "t"},)), "t")

    def test_layer_values_are_templates(self) -> None:
        layers = [{"A": "${B}/x", "B": "root"}]
        self.assertEqual(resolve_template("${A}", layers), "root/x")

    def test_layer_value_default_is_applied(self) -> None:
        layers = [{"A": "${B:-inner}"}]
        self.assertEqual(resolve_template("${A}", layers), "inner")

    def test_layer_value_chain_across_layers(self) -> None:
        layers = [{"A": "${B}"}, {"B": "${C}"}, {"C": "end"}]
        self.assertEqual(resolve_template("${A}", layers), "end")

    def test_layer_value_is_a_mapping_subclass(self) -> None:
        self.assertEqual(resolve_template("${A}", [_Mapping({"A": "m"})]), "m")

    def test_layer_value_with_literal_dollar(self) -> None:
        self.assertEqual(resolve_template("${A}", [{"A": "$1 {x}"}]), "$1 {x}")


class TestMissingKeys(unittest.TestCase):
    def test_missing_without_default_raises(self) -> None:
        with self.assertRaises(EnvMissingKeyError):
            resolve_template("${A}", [])

    def test_missing_error_names_variable(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_template("${NOPE}", [])
        self.assertEqual(ctx.exception.name, "NOPE")
        self.assertEqual(ctx.exception.chain, ())

    def test_missing_error_reports_reference_chain(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_template("${A}", [{"A": "${B}"}])
        self.assertEqual(ctx.exception.name, "B")
        self.assertEqual(ctx.exception.chain, ("A",))
        self.assertIn("referenced via A", str(ctx.exception))

    def test_missing_error_message_has_no_values(self) -> None:
        secret = "s3cr3t-value"
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_template("${A}", [{"A": secret + "${B}"}])
        self.assertNotIn(secret, str(ctx.exception))

    def test_missing_in_default_chain_raises(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_template("${A:-${B}}", [])
        self.assertEqual(ctx.exception.name, "B")

    def test_missing_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            resolve_template("${A}", [])

    def test_missing_is_env_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("${A}", [])


class TestCycles(unittest.TestCase):
    def test_self_reference_is_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_template("${A}", [{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_two_cycle_reports_path(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_template("${A}", [{"A": "${B}", "B": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_cycle_path_excludes_prefix(self) -> None:
        layers = [{"X": "${B}", "B": "${C}", "C": "${B}"}]
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_template("${X}", layers)
        self.assertEqual(ctx.exception.cycle, ("B", "C", "B"))

    def test_cycle_through_default(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_template("${A}", [{"A": "${B:-${A}}"}])

    def test_self_default_with_empty_value_is_cycle(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_template("${A}", [{"A": "${A:-x}"}])

    def test_cycle_is_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("${A}", [{"A": "${A}"}])

    def test_cycle_message_contains_path(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_template("${A}", [{"A": "${B}", "B": "${A}"}])
        self.assertIn("A -> B -> A", str(ctx.exception))

    def test_repeated_reference_without_cycle_is_fine(self) -> None:
        self.assertEqual(resolve_template("${A}${A}", [{"A": "x"}]), "xx")

    def test_diamond_is_not_a_cycle(self) -> None:
        layers = [{"A": "${B}${C}", "B": "${D}", "C": "${D}", "D": "d"}]
        self.assertEqual(resolve_template("${A}", layers), "dd")


class TestDepthLimits(unittest.TestCase):
    def test_long_chain_within_limit_resolves(self) -> None:
        layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(10)}]
        layers[0]["V10"] = "end"
        self.assertEqual(resolve_template("${V0}", layers), "end")

    def test_chain_beyond_limit_raises_resolve_error(self) -> None:
        count = MAX_DEPTH + 5
        layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(count)}]
        layers[0][f"V{count}"] = "end"
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_template("${V0}", layers)
        self.assertNotIsInstance(ctx.exception, EnvCycleError)

    def test_deep_default_nesting_raises_syntax_error(self) -> None:
        template = "${A:-" * (MAX_DEPTH + 2) + "x" + "}" * (MAX_DEPTH + 2)
        with self.assertRaises(TemplateSyntaxError):
            parse_template(template)

    def test_default_nesting_at_limit_parses(self) -> None:
        template = "${A:-" * MAX_DEPTH + "x" + "}" * MAX_DEPTH
        self.assertEqual(resolve_template(template, [{"A": "v"}]), "v")


class TestSyntaxErrors(unittest.TestCase):
    def test_unterminated_reference(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A", [])

    def test_unterminated_default(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A:-x", [])

    def test_unterminated_nested_default(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A:-${B}", [])

    def test_empty_name(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${}", [])

    def test_empty_name_with_default(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${:-x}", [])

    def test_name_starting_with_digit(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${1A}", [])

    def test_name_with_dash(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A-B}", [])

    def test_name_with_space(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A B}", [])

    def test_unsupported_operator(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A-default}", [])

    def test_unicode_name_rejected(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${\u00c4}", [])

    def test_syntax_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            resolve_template("${", [])

    def test_syntax_error_message_has_no_layer_value(self) -> None:
        secret = "tok" + "en-value"
        with self.assertRaises(TemplateSyntaxError) as ctx:
            resolve_template("${A}", [{"A": secret + "${"}])
        self.assertNotIn(secret, str(ctx.exception))

    def test_bad_layer_record_raises_even_if_unused(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A}", [{"A": "ok", "B": "${"}])

    def test_bad_layer_key_raises_even_if_unused(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A}", [{"A": "ok", "bad key": "x"}])

    def test_empty_layer_key_raises(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("x", [{"": "x"}])


class TestTypeErrors(unittest.TestCase):
    def test_template_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template(b"${A}", [])  # type: ignore[arg-type]

    def test_template_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template(None, [])  # type: ignore[arg-type]

    def test_template_list_rejected_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template(["${A}"], [])  # type: ignore[arg-type]

    def test_parse_template_rejects_int(self) -> None:
        with self.assertRaises(TypeError):
            parse_template(5)  # type: ignore[arg-type]

    def test_layers_must_be_sequence_not_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", "abc")  # type: ignore[arg-type]

    def test_layers_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", None)  # type: ignore[arg-type]

    def test_layers_empty_list_is_valid_not_default(self) -> None:
        self.assertEqual(resolve_template("x", []), "x")

    def test_layers_empty_tuple_is_valid(self) -> None:
        self.assertEqual(resolve_template("x", ()), "x")

    def test_layers_set_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", {"A": "1"})  # type: ignore[arg-type]

    def test_layer_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", ["A=1"])  # type: ignore[list-item]

    def test_layer_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [None])  # type: ignore[list-item]

    def test_layer_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [{1: "a"}])  # type: ignore[dict-item]

    def test_layer_key_tuple_rejected_before_hashing(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [{("A",): "a"}])  # type: ignore[dict-item]

    def test_layer_value_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [{"A": 1}])  # type: ignore[dict-item]

    def test_layer_value_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [{"A": ["a"]}])  # type: ignore[dict-item]

    def test_layer_value_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [{"A": True}])  # type: ignore[dict-item]

    def test_layer_value_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [{"A": None}])  # type: ignore[dict-item]

    def test_layer_value_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [{"A": b"a"}])  # type: ignore[dict-item]

    def test_resolve_templates_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            resolve_templates([("A", "x")], [])  # type: ignore[arg-type]

    def test_resolve_templates_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_templates({1: "x"}, [])  # type: ignore[dict-item]

    def test_resolve_templates_value_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_templates({"A": 1}, [])  # type: ignore[dict-item]

    def test_resolve_templates_bad_layer_type(self) -> None:
        with self.assertRaises(TypeError):
            resolve_templates({"A": "x"}, [5])  # type: ignore[list-item]


class TestResolveTemplates(unittest.TestCase):
    def test_empty_mapping_gives_empty_dict(self) -> None:
        self.assertEqual(resolve_templates({}, []), {})

    def test_empty_mapping_still_validates_layers(self) -> None:
        with self.assertRaises(TypeError):
            resolve_templates({}, [1])  # type: ignore[list-item]

    def test_results_sorted_by_name(self) -> None:
        result = resolve_templates({"ZED": "z", "ALPHA": "a", "MID": "m"}, [])
        self.assertEqual(list(result), ["ALPHA", "MID", "ZED"])
        self.assertEqual(result, {"ALPHA": "a", "MID": "m", "ZED": "z"})

    def test_insertion_order_does_not_change_result(self) -> None:
        first = resolve_templates({"B": "${A}", "A": "1"}, [{"A": "1"}])
        second = resolve_templates({"A": "1", "B": "${A}"}, [{"A": "1"}])
        self.assertEqual(list(first.items()), list(second.items()))

    def test_templates_resolved_against_layers(self) -> None:
        result = resolve_templates(
            {"URL": "http://${HOST:-localhost}:${PORT}"},
            [{"PORT": "8080"}],
        )
        self.assertEqual(result, {"URL": "http://localhost:8080"})

    def test_missing_key_in_one_template_raises(self) -> None:
        with self.assertRaises(EnvMissingKeyError):
            resolve_templates({"A": "${X}"}, [])

    def test_cycle_in_one_template_raises(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_templates({"OUT": "${A}"}, [{"A": "${A}"}])

    def test_template_key_is_not_a_variable(self) -> None:
        with self.assertRaises(EnvMissingKeyError):
            resolve_templates({"A": "${A}"}, [])

    def test_bad_template_key_rejected(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_templates({"bad key": "x"}, [])

    def test_empty_template_key_rejected(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_templates({"": "x"}, [])

    def test_bad_template_syntax_rejected_even_if_other_fails_first(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_templates({"A": "${X}", "B": "${"}, [])


class TestDataclasses(unittest.TestCase):
    def test_literal_is_frozen(self) -> None:
        node = Literal("x")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            node.text = "y"  # type: ignore[misc]

    def test_reference_is_frozen(self) -> None:
        node = Reference("A", None)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            node.name = "B"  # type: ignore[misc]

    def test_nodes_compare_by_value(self) -> None:
        self.assertEqual(parse_template("a${B:-c}"), parse_template("a${B:-c}"))

    def test_parse_is_deterministic(self) -> None:
        self.assertEqual(parse_template("${A:-${B}}"), parse_template("${A:-${B}}"))

    def test_error_classes_share_base(self) -> None:
        self.assertTrue(issubclass(TemplateSyntaxError, EnvResolveError))
        self.assertTrue(issubclass(EnvMissingKeyError, EnvResolveError))
        self.assertTrue(issubclass(EnvCycleError, EnvResolveError))


if __name__ == "__main__":
    unittest.main()
