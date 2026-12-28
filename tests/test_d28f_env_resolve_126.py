import dataclasses
import unittest

from repo_ready.d28f_env_resolve_126 import (
    MAX_CHAIN,
    MAX_NESTING,
    CycleError,
    EnvResolveError,
    EnvValue,
    Literal,
    MissingKeyError,
    Reference,
    TemplateSyntaxError,
    parse_template,
    resolve_all,
    resolve_template,
    resolve_value,
)


class TestParseTemplate(unittest.TestCase):
    def test_plain_text_is_one_literal(self) -> None:
        self.assertEqual(parse_template("abc"), (Literal("abc"),))

    def test_empty_template_has_no_segments(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_plain_reference(self) -> None:
        self.assertEqual(parse_template("${HOME}"), (Reference("HOME", None),))

    def test_reference_with_default(self) -> None:
        self.assertEqual(
            parse_template("${PORT:-8080}"),
            (Reference("PORT", (Literal("8080"),)),),
        )

    def test_empty_default_is_present_but_empty(self) -> None:
        self.assertEqual(parse_template("${X:-}"), (Reference("X", ()),))

    def test_nested_default(self) -> None:
        self.assertEqual(
            parse_template("${A:-${B:-x}}"),
            (Reference("A", (Reference("B", (Literal("x"),)),)),),
        )

    def test_lone_dollar_is_literal(self) -> None:
        self.assertEqual(parse_template("$HOME $"), (Literal("$HOME $"),))

    def test_brace_outside_default_is_literal(self) -> None:
        self.assertEqual(parse_template("a}b"), (Literal("a}b"),))

    def test_mixed_segments_keep_order(self) -> None:
        self.assertEqual(
            parse_template("x${A}y"),
            (Literal("x"), Reference("A", None), Literal("y")),
        )

    def test_unterminated_reference(self) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            parse_template("a${HOME")
        self.assertEqual(ctx.exception.position, 7)

    def test_unterminated_default(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            parse_template("${A:-b")

    def test_invalid_name_starting_with_digit(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            parse_template("${1A}")

    def test_empty_name(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            parse_template("${}")

    def test_bad_character_after_name(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            parse_template("${A-b}")

    def test_nesting_limit(self) -> None:
        deep = "".join("${A:-" for _ in range(MAX_NESTING + 1)) + "x" + "}" * (MAX_NESTING + 1)
        with self.assertRaises(TemplateSyntaxError):
            parse_template(deep)

    def test_nesting_at_limit_is_accepted(self) -> None:
        ok = "".join("${A:-" for _ in range(MAX_NESTING)) + "x" + "}" * MAX_NESTING
        parse_template(ok)

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_template(b"x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_template(None)  # type: ignore[arg-type]


class TestResolveTemplate(unittest.TestCase):
    def test_plain_text_no_layers(self) -> None:
        self.assertEqual(resolve_template("hello", []), "hello")

    def test_empty_template(self) -> None:
        self.assertEqual(resolve_template("", ({"A": "1"},)), "")

    def test_simple_substitution(self) -> None:
        self.assertEqual(resolve_template("v=${A}", ({"A": "1"},)), "v=1")

    def test_default_used_when_unset(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", []), "fallback")

    def test_default_used_when_empty(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", ({"A": ""},)), "fallback")

    def test_default_not_used_when_set(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", ({"A": "x"},)), "x")

    def test_set_empty_without_default_is_empty(self) -> None:
        self.assertEqual(resolve_template("[${A}]", ({"A": ""},)), "[]")

    def test_nested_default_chain(self) -> None:
        layers = ({"C": "deep"},)
        self.assertEqual(resolve_template("${A:-${B:-${C}}}", layers), "deep")

    def test_layered_reference_expands_recursively(self) -> None:
        layers = ({"URL": "http://${HOST}:${PORT:-80}"}, {"HOST": "example"})
        self.assertEqual(resolve_template("${URL}", layers), "http://example:80")

    def test_first_layer_wins(self) -> None:
        layers = ({"A": "first"}, {"A": "second", "B": "b"})
        self.assertEqual(resolve_template("${A}${B}", layers), "firstb")

    def test_missing_key_reports_key(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_template("${NOPE}", [])
        self.assertEqual(ctx.exception.key, "NOPE")
        self.assertEqual(ctx.exception.chain, ())

    def test_missing_key_reports_chain(self) -> None:
        layers = ({"A": "${B}"}, {"C": "x"})
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_template("${A}", layers)
        self.assertEqual(ctx.exception.key, "B")
        self.assertEqual(ctx.exception.chain, ("A",))
        self.assertIn("'B'", str(ctx.exception))
        self.assertIn("A", str(ctx.exception))

    def test_missing_key_in_unused_default_is_fine(self) -> None:
        self.assertEqual(resolve_template("${A:-${MISSING}}", ({"A": "x"},)), "x")

    def test_default_is_used_for_missing_reference_inside_default(self) -> None:
        self.assertEqual(resolve_template("${A:-${B:-z}}", []), "z")

    def test_self_reference_is_cycle(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_template("${A}", ({"A": "${A}"},))
        self.assertEqual(ctx.exception.chain, ("A", "A"))

    def test_two_name_cycle(self) -> None:
        layers = ({"A": "${B}", "B": "x${A}"},)
        with self.assertRaises(CycleError) as ctx:
            resolve_template("${A}", layers)
        self.assertEqual(ctx.exception.chain, ("A", "B", "A"))
        self.assertEqual(str(ctx.exception), "cyclic reference: A -> B -> A")

    def test_cycle_through_default(self) -> None:
        layers = ({"A": "${B:-1}", "B": "${A:-2}"},)
        with self.assertRaises(CycleError):
            resolve_template("${A}", layers)

    def test_cycle_only_when_reached(self) -> None:
        layers = ({"A": "ok", "B": "${B}"},)
        self.assertEqual(resolve_template("${A}", layers), "ok")

    def test_long_chain_is_error_not_recursion(self) -> None:
        layers = ({f"V{i}": f"${{V{i + 1}}}" for i in range(MAX_CHAIN + 5)},)
        with self.assertRaises(EnvResolveError):
            resolve_template("${V0}", layers)

    def test_repeated_references_do_not_blow_up(self) -> None:
        depth = 20
        layers = ({f"V{i}": f"${{V{i + 1}}}${{V{i + 1}}}" for i in range(depth)} | {f"V{depth}": "x"},)
        self.assertEqual(resolve_template("${V0}", layers), "x" * (2**depth))

    def test_wrong_template_type(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template(None, [])  # type: ignore[arg-type]

    def test_layers_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", {"A": "1"})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            resolve_template("x", "A=1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            resolve_template("x", None)  # type: ignore[arg-type]

    def test_layer_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            resolve_template("x", [{"A": "1"}, ["A", "1"]])  # type: ignore[list-item]
        self.assertIn("layer 1", str(ctx.exception))

    def test_layer_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [{1: "a"}])  # type: ignore[dict-item]

    def test_layer_value_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [{"A": ["1"]}])  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            resolve_template("x", [{"A": None}])  # type: ignore[dict-item]

    def test_invalid_layer_name_is_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("x", [{"A-B": "1"}])
        with self.assertRaises(EnvResolveError):
            resolve_template("x", [{"": "1"}])

    def test_malformed_unused_record_still_rejected(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("plain", [{"UNUSED": "${oops"}])


class TestResolveValue(unittest.TestCase):
    def test_returns_expanded_value(self) -> None:
        self.assertEqual(resolve_value("B", ({"A": "a", "B": "${A}b"},)), "ab")

    def test_missing_name(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_value("B", ({"A": "a"},))
        self.assertEqual(ctx.exception.key, "B")

    def test_empty_layers_missing(self) -> None:
        with self.assertRaises(MissingKeyError):
            resolve_value("B", [])

    def test_cycle(self) -> None:
        with self.assertRaises(CycleError):
            resolve_value("A", ({"A": "${A}"},))

    def test_invalid_name(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_value("1A", [])
        with self.assertRaises(EnvResolveError):
            resolve_value("A B", [])

    def test_name_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_value(["A"], [])  # type: ignore[arg-type]


class TestResolveAll(unittest.TestCase):
    def test_empty_layers_give_empty_tuple(self) -> None:
        self.assertEqual(resolve_all([]), ())

    def test_empty_layer_gives_empty_tuple(self) -> None:
        self.assertEqual(resolve_all([{}]), ())

    def test_sorted_by_name(self) -> None:
        result = resolve_all(({"Z": "1", "A": "2"}, {"M": "3"}))
        self.assertEqual(
            result,
            (EnvValue("A", "2"), EnvValue("M", "3"), EnvValue("Z", "1")),
        )

    def test_deterministic_regardless_of_insertion_order(self) -> None:
        first = resolve_all(({"B": "1", "A": "2"},))
        second = resolve_all(({"A": "2", "B": "1"},))
        self.assertEqual(first, second)

    def test_resolves_references_across_entries(self) -> None:
        result = resolve_all(({"A": "${B}-${C:-c}", "B": "b"},))
        self.assertEqual(result, (EnvValue("A", "b-c"), EnvValue("B", "b")))

    def test_selected_names(self) -> None:
        result = resolve_all(({"A": "1", "B": "2", "C": "3"},), names=["C", "A"])
        self.assertEqual(result, (EnvValue("A", "1"), EnvValue("C", "3")))

    def test_names_accepts_tuple_set_frozenset(self) -> None:
        layers = ({"A": "1", "B": "2"},)
        expected = (EnvValue("A", "1"),)
        self.assertEqual(resolve_all(layers, names=("A",)), expected)
        self.assertEqual(resolve_all(layers, names={"A"}), expected)
        self.assertEqual(resolve_all(layers, names=frozenset({"A"})), expected)

    def test_duplicate_names_are_deduplicated(self) -> None:
        result = resolve_all(({"A": "1"},), names=["A", "A"])
        self.assertEqual(result, (EnvValue("A", "1"),))

    def test_empty_names_give_empty_tuple(self) -> None:
        self.assertEqual(resolve_all(({"A": "1"},), names=[]), ())

    def test_requested_missing_name(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_all(({"A": "1"},), names=["A", "NOPE"])
        self.assertEqual(ctx.exception.key, "NOPE")

    def test_cycle_in_any_entry_is_reported(self) -> None:
        with self.assertRaises(CycleError):
            resolve_all(({"A": "ok", "B": "${B}"},))

    def test_cycle_outside_selected_names_is_not_reached(self) -> None:
        result = resolve_all(({"A": "ok", "B": "${B}"},), names=["A"])
        self.assertEqual(result, (EnvValue("A", "ok"),))

    def test_malformed_unselected_record_still_rejected(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_all(({"A": "1", "B": "${bad"},), names=["A"])

    def test_names_must_be_collection_not_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_all(({"A": "1"},), names="A")  # type: ignore[arg-type]

    def test_names_must_be_str_elements(self) -> None:
        with self.assertRaises(TypeError):
            resolve_all(({"A": "1"},), names=[["A"]])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            resolve_all(({"A": "1"},), names={1})  # type: ignore[arg-type]

    def test_invalid_requested_name(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_all(({"A": "1"},), names=["a-b"])

    def test_layers_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            resolve_all({"A": "1"})  # type: ignore[arg-type]

    def test_result_is_frozen(self) -> None:
        result = resolve_all(({"A": "1"},))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result[0].value = "2"  # type: ignore[misc]


class TestErrorHierarchy(unittest.TestCase):
    def test_all_errors_are_value_errors(self) -> None:
        for cls in (TemplateSyntaxError, CycleError, MissingKeyError):
            self.assertTrue(issubclass(cls, EnvResolveError))
            self.assertTrue(issubclass(cls, ValueError))


if __name__ == "__main__":
    unittest.main()
