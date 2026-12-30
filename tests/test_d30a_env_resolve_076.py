import dataclasses
import unittest
from collections import OrderedDict
from collections.abc import Mapping

from repo_ready.d30a_env_resolve_076 import (
    MAX_EXPANSION_DEPTH,
    MAX_NESTING,
    CyclicReferenceError,
    EnvResolveError,
    Literal,
    MalformedTemplateError,
    MissingVariableError,
    Reference,
    parse_template,
    resolve_env_template,
)


class ResolveHappyPathTests(unittest.TestCase):
    def test_plain_reference_uses_value(self) -> None:
        self.assertEqual(resolve_env_template("${HOST}", [{"HOST": "db"}]), "db")

    def test_literal_text_is_kept(self) -> None:
        self.assertEqual(resolve_env_template("http://${HOST}:8080/x", [{"HOST": "db"}]), "http://db:8080/x")

    def test_default_used_when_unset(self) -> None:
        self.assertEqual(resolve_env_template("${PORT:-8080}", [{}]), "8080")

    def test_default_ignored_when_set(self) -> None:
        self.assertEqual(resolve_env_template("${PORT:-8080}", [{"PORT": "9000"}]), "9000")

    def test_default_used_when_value_is_empty(self) -> None:
        self.assertEqual(resolve_env_template("${PORT:-8080}", [{"PORT": ""}]), "8080")

    def test_empty_default_is_valid(self) -> None:
        self.assertEqual(resolve_env_template("[${TAG:-}]", [{}]), "[]")

    def test_plain_reference_to_empty_value_is_empty(self) -> None:
        self.assertEqual(resolve_env_template("[${TAG}]", [{"TAG": ""}]), "[]")

    def test_earlier_layer_takes_precedence(self) -> None:
        layers = [{"A": "first"}, {"A": "second", "B": "b"}]
        self.assertEqual(resolve_env_template("${A}-${B}", layers), "first-b")

    def test_later_layer_fills_missing_name(self) -> None:
        self.assertEqual(resolve_env_template("${B}", [{}, {"B": "x"}]), "x")

    def test_value_is_itself_a_template(self) -> None:
        layers = [{"URL": "http://${HOST:-localhost}:${PORT}"}, {"PORT": "1"}]
        self.assertEqual(resolve_env_template("${URL}", layers), "http://localhost:1")

    def test_default_can_reference_other_variable(self) -> None:
        self.assertEqual(resolve_env_template("${A:-${B:-z}}", [{"B": "bee"}]), "bee")

    def test_nested_default_falls_back_to_inner_default(self) -> None:
        self.assertEqual(resolve_env_template("${A:-${B:-z}}", [{}]), "z")

    def test_dollar_without_brace_is_literal(self) -> None:
        self.assertEqual(resolve_env_template("cost $5 and $HOME", [{}]), "cost $5 and $HOME")

    def test_closing_brace_outside_reference_is_literal(self) -> None:
        self.assertEqual(resolve_env_template("a}b", []), "a}b")

    def test_same_name_twice_resolves_each_time(self) -> None:
        self.assertEqual(resolve_env_template("${A}${A}", [{"A": "x"}]), "xx")

    def test_diamond_reference_is_not_a_cycle(self) -> None:
        layers = [{"A": "${B}${C}", "B": "${D}", "C": "${D}", "D": "d"}]
        self.assertEqual(resolve_env_template("${A}", layers), "dd")

    def test_ordered_dict_layer_accepted(self) -> None:
        self.assertEqual(resolve_env_template("${A}", (OrderedDict(A="o"),)), "o")

    def test_empty_template_returns_empty_string(self) -> None:
        self.assertEqual(resolve_env_template("", [{"A": "x"}]), "")

    def test_template_without_references_ignores_layers(self) -> None:
        self.assertEqual(resolve_env_template("plain", []), "plain")


class ResolveEdgeCaseTests(unittest.TestCase):
    def test_empty_layers_sequence_is_valid(self) -> None:
        self.assertEqual(resolve_env_template("${A:-d}", []), "d")

    def test_empty_layer_mapping_is_valid(self) -> None:
        self.assertEqual(resolve_env_template("${A:-d}", [{}, {}]), "d")

    def test_tuple_layers_accepted(self) -> None:
        self.assertEqual(resolve_env_template("${A}", ({"A": "t"},)), "t")

    def test_default_containing_colon_and_dash(self) -> None:
        self.assertEqual(resolve_env_template("${A:-x:-y}", [{}]), "x:-y")

    def test_default_containing_closing_brace_inside_nested_reference(self) -> None:
        self.assertEqual(resolve_env_template("${A:-{${B:-}}}", [{}]), "{}")

    def test_value_with_literal_dollar_brace_free_text(self) -> None:
        self.assertEqual(resolve_env_template("${A}", [{"A": "$HOME}"}]), "$HOME}")

    def test_value_containing_reference_text_is_expanded_not_copied(self) -> None:
        self.assertEqual(resolve_env_template("${A}", [{"A": "${B:-b}"}]), "b")

    def test_missing_names_are_sorted_and_deduplicated(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env_template("${Z}${A}${Z}${M}", [{}])
        self.assertEqual(ctx.exception.names, ("A", "M", "Z"))

    def test_missing_error_message_lists_names(self) -> None:
        with self.assertRaisesRegex(MissingVariableError, "A, B"):
            resolve_env_template("${B}${A}", [])

    def test_every_missing_name_reported_not_just_first(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env_template("${X}${Y:-ok}${W}", [{}])
        self.assertEqual(ctx.exception.names, ("W", "X"))

    def test_missing_in_value_chain_reported(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env_template("${A}", [{"A": "${B}"}])
        self.assertEqual(ctx.exception.names, ("B",))

    def test_missing_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env_template("${A}", [])

    def test_unused_bad_branch_is_not_evaluated(self) -> None:
        self.assertEqual(resolve_env_template("${A:-${B}}", [{"A": "a"}]), "a")

    def test_missing_name_inside_default_is_reported_when_default_used(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env_template("${A:-${B}}", [{"A": ""}])
        self.assertEqual(ctx.exception.names, ("B",))

    def test_missing_name_inside_unused_default_is_not_reported(self) -> None:
        self.assertEqual(resolve_env_template("${A:-${B:-q}}", [{"A": "v"}]), "v")

    def test_self_default_with_value_is_fine(self) -> None:
        self.assertEqual(resolve_env_template("${A:-${A}}", [{"A": "5"}]), "5")

    def test_expansion_depth_limit_boundary(self) -> None:
        names = [f"V{i}" for i in range(MAX_EXPANSION_DEPTH + 1)]
        layer = {names[i]: "${" + names[i + 1] + "}" for i in range(MAX_EXPANSION_DEPTH)}
        layer[names[-1]] = "end"
        with self.assertRaisesRegex(EnvResolveError, "deeper than"):
            resolve_env_template("${V0}", [layer])

    def test_expansion_chain_at_limit_resolves(self) -> None:
        names = [f"V{i}" for i in range(MAX_EXPANSION_DEPTH)]
        layer = {names[i]: "${" + names[i + 1] + "}" for i in range(MAX_EXPANSION_DEPTH - 1)}
        layer[names[-1]] = "end"
        self.assertEqual(resolve_env_template("${V0}", [layer]), "end")


class ParseTemplateTests(unittest.TestCase):
    def test_parse_returns_literal_and_reference_dataclasses(self) -> None:
        segments = parse_template("a${B:-c}d")
        self.assertEqual(
            segments,
            (Literal("a"), Reference("B", (Literal("c"),)), Literal("d")),
        )

    def test_parse_plain_reference_has_no_default(self) -> None:
        self.assertEqual(parse_template("${B}"), (Reference("B", None),))

    def test_parse_empty_template(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_segments_are_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Literal("x").text = "y"  # type: ignore[misc]

    def test_parse_is_deterministic(self) -> None:
        self.assertEqual(parse_template("${A:-${B}}x"), parse_template("${A:-${B}}x"))

    def test_nesting_limit_boundary_parses(self) -> None:
        template = "${A" + ":-${A" * (MAX_NESTING - 1) + "}" * (MAX_NESTING)
        self.assertTrue(parse_template(template))

    def test_nesting_beyond_limit_rejected(self) -> None:
        template = "${A" + ":-${A" * (MAX_NESTING + 1) + "}" * (MAX_NESTING + 2)
        with self.assertRaisesRegex(MalformedTemplateError, "nested deeper"):
            parse_template(template)


class CycleDetectionTests(unittest.TestCase):
    def test_self_reference_through_value(self) -> None:
        with self.assertRaises(CyclicReferenceError) as ctx:
            resolve_env_template("${A}", [{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_two_step_cycle_reports_path(self) -> None:
        with self.assertRaises(CyclicReferenceError) as ctx:
            resolve_env_template("${A}", [{"A": "${B}", "B": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))
        self.assertIn("A -> B -> A", str(ctx.exception))

    def test_cycle_only_reported_for_reached_part(self) -> None:
        layers = [{"A": "a", "B": "${C}", "C": "${B}"}]
        self.assertEqual(resolve_env_template("${A}", layers), "a")

    def test_cycle_through_default(self) -> None:
        with self.assertRaises(CyclicReferenceError):
            resolve_env_template("${A:-${A:-x}}", [{}])

    def test_cycle_is_value_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env_template("${A}", [{"A": "${A}"}])

    def test_cycle_in_default_chain(self) -> None:
        with self.assertRaises(CyclicReferenceError) as ctx:
            resolve_env_template("${X:-${Y:-${X}}}", [{}])
        self.assertEqual(ctx.exception.cycle, ("X", "Y", "X"))


class MalformedTemplateTests(unittest.TestCase):
    def test_unterminated_reference(self) -> None:
        with self.assertRaisesRegex(MalformedTemplateError, "unterminated"):
            resolve_env_template("${A", [{"A": "x"}])

    def test_unterminated_default(self) -> None:
        with self.assertRaisesRegex(MalformedTemplateError, "unterminated default"):
            parse_template("${A:-b")

    def test_unterminated_nested_default(self) -> None:
        with self.assertRaises(MalformedTemplateError):
            parse_template("${A:-${B:-c}")

    def test_empty_name_rejected(self) -> None:
        with self.assertRaises(MalformedTemplateError):
            parse_template("${}")

    def test_name_starting_with_digit_rejected(self) -> None:
        with self.assertRaises(MalformedTemplateError):
            parse_template("${1A}")

    def test_name_with_dash_rejected(self) -> None:
        with self.assertRaises(MalformedTemplateError):
            parse_template("${A-B}")

    def test_single_colon_operator_rejected(self) -> None:
        with self.assertRaisesRegex(MalformedTemplateError, "':-'"):
            parse_template("${A:B}")

    def test_trailing_brace_only_after_name_rejected(self) -> None:
        with self.assertRaises(MalformedTemplateError):
            parse_template("${A }")

    def test_malformed_value_reports_variable(self) -> None:
        with self.assertRaisesRegex(MalformedTemplateError, "value of 'A'"):
            resolve_env_template("${A}", [{"A": "${oops"}])

    def test_malformed_unused_value_is_not_expanded(self) -> None:
        self.assertEqual(resolve_env_template("${A}", [{"A": "ok"}, {"B": "${oops"}]), "ok")


class ValidationTests(unittest.TestCase):
    def test_template_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template(None, [])  # type: ignore[arg-type]

    def test_template_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template(b"${A}", [])  # type: ignore[arg-type]

    def test_template_int_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_template(3)  # type: ignore[arg-type]

    def test_layers_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("x", None)  # type: ignore[arg-type]

    def test_layers_single_mapping_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("${A}", {"A": "x"})  # type: ignore[arg-type]

    def test_layers_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("x", "abc")  # type: ignore[arg-type]

    def test_layers_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("x", b"abc")  # type: ignore[arg-type]

    def test_layer_not_mapping_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, r"layers\[1\]"):
            resolve_env_template("x", [{}, ["A", "x"]])  # type: ignore[list-item]

    def test_layer_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("x", [None])  # type: ignore[list-item]

    def test_non_str_value_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "must be str"):
            resolve_env_template("${A}", [{"A": 1}])  # type: ignore[dict-item]

    def test_list_value_rejected_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("${A}", [{"A": ["x"]}])  # type: ignore[dict-item]

    def test_none_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("${A:-d}", [{"A": None}])  # type: ignore[dict-item]

    def test_bool_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("${A}", [{"A": False}])  # type: ignore[dict-item]

    def test_unused_bad_record_still_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("plain", [{"A": "ok"}, {"B": 2}])  # type: ignore[dict-item]

    def test_non_str_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("plain", [{1: "x"}])  # type: ignore[dict-item]

    def test_tuple_key_rejected_without_hashing_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("plain", [{("A", "B"): "x"}])  # type: ignore[dict-item]

    def test_invalid_key_name_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "invalid variable name"):
            resolve_env_template("plain", [{"": "x"}])

    def test_key_with_space_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_template("plain", [{"A B": "x"}])

    def test_empty_custom_mapping_layer_accepted(self) -> None:
        class Odd(Mapping):
            def __getitem__(self, key):
                raise KeyError(key)

            def __iter__(self):
                return iter(())

            def __len__(self):
                return 0

        self.assertEqual(resolve_env_template("x", [Odd()]), "x")


if __name__ == "__main__":
    unittest.main()
