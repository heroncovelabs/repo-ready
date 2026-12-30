import unittest

from repo_ready.d30b_env_resolve_146 import (
    MAX_DEPTH,
    CycleError,
    EnvResolveError,
    MissingVariableError,
    Ref,
    TemplateSyntaxError,
    parse_template,
    references,
    resolve_all,
    resolve_template,
)


class TestLiterals(unittest.TestCase):
    def test_empty_template_resolves_to_empty_string(self) -> None:
        self.assertEqual(resolve_template("", []), "")

    def test_plain_text_is_unchanged(self) -> None:
        self.assertEqual(resolve_template("plain/text", []), "plain/text")

    def test_lone_dollar_and_brace_are_literal(self) -> None:
        self.assertEqual(resolve_template("$5 and } and $", []), "$5 and } and $")

    def test_empty_layers_are_allowed(self) -> None:
        self.assertEqual(resolve_template("x", ()), "x")


class TestReferences(unittest.TestCase):
    def test_simple_reference(self) -> None:
        self.assertEqual(resolve_template("${A}", [{"A": "1"}]), "1")

    def test_reference_inside_text(self) -> None:
        self.assertEqual(resolve_template("a-${A}-b", [{"A": "mid"}]), "a-mid-b")

    def test_multiple_references(self) -> None:
        self.assertEqual(resolve_template("${A}${B}", [{"A": "x", "B": "y"}]), "xy")

    def test_empty_set_value_is_used_for_bare_reference(self) -> None:
        self.assertEqual(resolve_template("[${A}]", [{"A": ""}]), "[]")

    def test_default_used_when_missing(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", [{}]), "fallback")

    def test_value_wins_over_default(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", [{"A": "set"}]), "set")

    def test_empty_value_falls_back_to_default(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", [{"A": ""}]), "fallback")

    def test_empty_default_is_allowed(self) -> None:
        self.assertEqual(resolve_template("<${A:-}>", [{}]), "<>")

    def test_default_may_contain_literal_text_and_dollars(self) -> None:
        self.assertEqual(resolve_template("${A:-a $ b}", []), "a $ b")

    def test_default_may_contain_plain_closing_brace_only_as_terminator(self) -> None:
        self.assertEqual(resolve_template("${A:-x}}", []), "x}")

    def test_nested_default(self) -> None:
        self.assertEqual(resolve_template("${A:-${B:-deep}}", [{}]), "deep")

    def test_nested_default_uses_inner_value(self) -> None:
        self.assertEqual(resolve_template("${A:-${B:-deep}}", [{"B": "b"}]), "b")

    def test_default_with_reference_to_defined_value(self) -> None:
        self.assertEqual(resolve_template("${A:-${B}/x}", [{"B": "root"}]), "root/x")


class TestLayers(unittest.TestCase):
    def test_earlier_layer_overrides_later(self) -> None:
        layers = [{"A": "first"}, {"A": "second"}]
        self.assertEqual(resolve_template("${A}", layers), "first")

    def test_later_layer_supplies_missing_name(self) -> None:
        layers = [{"A": "1"}, {"B": "2"}]
        self.assertEqual(resolve_template("${A}${B}", layers), "12")

    def test_empty_earlier_value_hides_later_layer_for_bare_reference(self) -> None:
        layers = [{"A": ""}, {"A": "later"}]
        self.assertEqual(resolve_template("${A}", layers), "")

    def test_layer_value_is_expanded_as_template(self) -> None:
        layers = [{"BIN": "${PREFIX}/bin"}, {"PREFIX": "/opt"}]
        self.assertEqual(resolve_template("${BIN}", layers), "/opt/bin")

    def test_layer_value_with_default(self) -> None:
        layers = [{"BIN": "${PREFIX:-/usr}/bin"}, {}]
        self.assertEqual(resolve_template("${BIN}", layers), "/usr/bin")

    def test_three_level_chain(self) -> None:
        layers = [{"A": "${B}!", "B": "${C}?"}, {"C": "end"}]
        self.assertEqual(resolve_template("${A}", layers), "end?!")

    def test_list_and_tuple_layers_are_equivalent(self) -> None:
        mapping = {"A": "v"}
        self.assertEqual(resolve_template("${A}", [mapping]), resolve_template("${A}", (mapping,)))


class TestErrors(unittest.TestCase):
    def test_missing_without_default_raises(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_template("${NOPE}", [{}])
        self.assertEqual(ctx.exception.name, "NOPE")
        self.assertEqual(ctx.exception.path, ("NOPE",))

    def test_missing_diagnostic_carries_chain(self) -> None:
        layers = [{"A": "${B}"}]
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_template("${A}", layers)
        self.assertEqual(ctx.exception.name, "B")
        self.assertEqual(ctx.exception.path, ("A", "B"))
        self.assertIn("A -> B", str(ctx.exception))

    def test_missing_inside_default_of_unset_is_reported(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_template("${A:-${B}}", [{}])
        self.assertEqual(ctx.exception.path, ("A", "B"))

    def test_self_reference_is_cycle(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_template("${A}", [{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_two_name_cycle(self) -> None:
        layers = [{"A": "${B}", "B": "${A}"}]
        with self.assertRaises(CycleError) as ctx:
            resolve_template("${A}", layers)
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_cycle_reached_from_outside_reports_only_the_loop(self) -> None:
        layers = [{"A": "${B}", "B": "${C}", "C": "${B}"}]
        with self.assertRaises(CycleError) as ctx:
            resolve_template("${X:-${A}}", layers)
        self.assertEqual(ctx.exception.cycle, ("B", "C", "B"))

    def test_cycle_through_default(self) -> None:
        with self.assertRaises(CycleError):
            resolve_template("${A:-${A}}", [{}])

    def test_cycle_is_an_env_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("${A}", [{"A": "${A}"}])

    def test_repeated_name_that_is_not_a_cycle_is_fine(self) -> None:
        layers = [{"A": "x", "B": "${A}${A}"}]
        self.assertEqual(resolve_template("${B}${A}", layers), "xxx")

    def test_unclosed_reference(self) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            resolve_template("${A", [{"A": "1"}])
        self.assertEqual(ctx.exception.offset, 3)

    def test_unclosed_default(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A:-x", [])

    def test_empty_name(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${}", [])

    def test_name_starting_with_digit(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${1A}", [])

    def test_invalid_character_after_name(self) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            resolve_template("${A-x}", [])
        self.assertEqual(ctx.exception.offset, 3)

    def test_name_with_trailing_newline_is_rejected(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A\n}", [{"A": "1"}])

    def test_malformed_layer_value_is_syntax_error(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A}", [{"A": "${"}])

    def test_nesting_beyond_limit_is_syntax_error(self) -> None:
        template = "${A:-" * (MAX_DEPTH + 1) + "x" + "}" * (MAX_DEPTH + 1)
        with self.assertRaises(TemplateSyntaxError):
            parse_template(template)

    def test_value_chain_beyond_limit_is_error(self) -> None:
        layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(MAX_DEPTH + 5)}]
        with self.assertRaises(EnvResolveError):
            resolve_template("${V0}", layers)

    def test_template_must_be_str(self) -> None:
        for bad in (None, b"${A}", 1, ["${A}"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_template(bad, [])  # type: ignore[arg-type]

    def test_layers_must_be_list_or_tuple(self) -> None:
        for bad in (None, {"A": "1"}, "A=1", ({"A": "1"},) and iter([{"A": "1"}])):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_template("${A}", bad)  # type: ignore[arg-type]

    def test_layer_must_be_mapping(self) -> None:
        for bad in (None, ["A"], "A=1", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_template("x", [bad])  # type: ignore[list-item]

    def test_layer_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [{1: "a"}])  # type: ignore[dict-item]

    def test_layer_key_must_be_valid_name(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("x", [{"BAD-NAME": "a"}])

    def test_layer_value_must_be_str(self) -> None:
        for bad in (None, 1, ["a"], b"a"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_template("x", [{"A": bad}])  # type: ignore[dict-item]


class TestParse(unittest.TestCase):
    def test_parse_splits_literals_and_refs(self) -> None:
        self.assertEqual(
            parse_template("a${B:-c}d"),
            ("a", Ref("B", ("c",)), "d"),
        )

    def test_parse_plain_reference_has_no_default(self) -> None:
        self.assertEqual(parse_template("${B}"), (Ref("B"),))

    def test_parse_empty_default_is_empty_tuple(self) -> None:
        self.assertEqual(parse_template("${B:-}"), (Ref("B", ()),))

    def test_parse_empty_template(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_parse_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_template(None)  # type: ignore[arg-type]

    def test_ref_is_hashable_and_comparable(self) -> None:
        self.assertEqual(Ref("A"), Ref("A", None))
        self.assertEqual(len({Ref("A"), Ref("A")}), 1)


class TestReferencesFunction(unittest.TestCase):
    def test_sorted_unique_names(self) -> None:
        self.assertEqual(references("${Z}${A}${Z}"), ("A", "Z"))

    def test_includes_names_inside_defaults(self) -> None:
        self.assertEqual(references("${A:-${C}${B}}"), ("A", "B", "C"))

    def test_empty_when_no_references(self) -> None:
        self.assertEqual(references("none"), ())

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            references(3)  # type: ignore[arg-type]


class TestResolveAll(unittest.TestCase):
    def test_empty_mapping_gives_empty_dict(self) -> None:
        self.assertEqual(resolve_all({}, []), {})

    def test_results_are_sorted_by_key(self) -> None:
        result = resolve_all({"B": "${A}", "A": "1", "C": "x"}, [{"A": "1"}])
        self.assertEqual(list(result), ["A", "B", "C"])
        self.assertEqual(result, {"A": "1", "B": "1", "C": "x"})

    def test_uses_layers(self) -> None:
        result = resolve_all({"OUT": "${HOME_DIR:-/tmp}/out"}, [{}])
        self.assertEqual(result, {"OUT": "/tmp/out"})

    def test_error_in_one_template_propagates(self) -> None:
        with self.assertRaises(MissingVariableError):
            resolve_all({"OK": "x", "BAD": "${NOPE}"}, [{}])

    def test_mapping_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            resolve_all([("A", "1")], [])  # type: ignore[arg-type]

    def test_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_all({1: "x"}, [])  # type: ignore[dict-item]

    def test_key_must_be_valid_name(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_all({"a b": "x"}, [])

    def test_value_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_all({"A": None}, [])  # type: ignore[dict-item]

    def test_layers_are_validated(self) -> None:
        with self.assertRaises(TypeError):
            resolve_all({"A": "x"}, None)  # type: ignore[arg-type]


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_give_same_result(self) -> None:
        layers = [{"A": "${B}", "B": "v"}]
        first = resolve_all({"X": "${A}", "Y": "${B:-d}"}, layers)
        for _ in range(5):
            self.assertEqual(resolve_all({"X": "${A}", "Y": "${B:-d}"}, layers), first)

    def test_key_insertion_order_does_not_change_output(self) -> None:
        one = resolve_all({"A": "1", "B": "2"}, [])
        two = resolve_all({"B": "2", "A": "1"}, [])
        self.assertEqual(one, two)
        self.assertEqual(list(one), list(two))


if __name__ == "__main__":
    unittest.main()
