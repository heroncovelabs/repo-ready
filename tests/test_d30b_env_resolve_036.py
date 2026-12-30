import unittest

from repo_ready.d30b_env_resolve_036 import (
    DEFAULT_MAX_DEPTH,
    EnvCycleError,
    EnvMissingError,
    EnvResolveError,
    EnvSyntaxError,
    ResolvedVariable,
    extract_references,
    resolve_all,
    resolve_template,
)


class TestHappyPaths(unittest.TestCase):
    def test_plain_text_passes_through(self) -> None:
        self.assertEqual(resolve_template("hello world", {}), "hello world")

    def test_empty_template_is_empty_string(self) -> None:
        self.assertEqual(resolve_template("", {}), "")

    def test_simple_reference(self) -> None:
        self.assertEqual(resolve_template("x=${A}", {"A": "1"}), "x=1")

    def test_default_used_when_unset(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", {}), "fallback")

    def test_set_value_beats_default(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", {"A": "real"}), "real")

    def test_default_used_when_value_empty(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", {"A": ""}), "fallback")

    def test_empty_default_gives_empty_string(self) -> None:
        self.assertEqual(resolve_template("[${A:-}]", {}), "[]")

    def test_set_empty_without_default_expands_to_empty(self) -> None:
        self.assertEqual(resolve_template("[${A}]", {"A": ""}), "[]")

    def test_dollar_without_brace_is_literal(self) -> None:
        self.assertEqual(resolve_template("cost $5 and $ $$", {}), "cost $5 and $ $$")

    def test_stray_close_brace_is_literal(self) -> None:
        self.assertEqual(resolve_template("a}b", {}), "a}b")

    def test_multiple_placeholders(self) -> None:
        self.assertEqual(resolve_template("${A}:${B:-2}", {"A": "1"}), "1:2")

    def test_value_with_nested_reference(self) -> None:
        layers = {"HOST": "${BASE}.local", "BASE": "svc"}
        self.assertEqual(resolve_template("${HOST}", layers), "svc.local")

    def test_nested_default(self) -> None:
        self.assertEqual(resolve_template("${A:-${B:-deep}}", {}), "deep")
        self.assertEqual(resolve_template("${A:-${B:-deep}}", {"B": "b"}), "b")

    def test_first_close_brace_ends_default(self) -> None:
        # The first '}' closes the placeholder; the rest is literal text.
        self.assertEqual(resolve_template("${A:-{x}$y}", {}), "{x$y}")

    def test_first_layer_wins(self) -> None:
        layers = [{"A": "top"}, {"A": "bottom", "B": "b"}]
        self.assertEqual(resolve_template("${A}${B}", layers), "topb")

    def test_tuple_of_layers_accepted(self) -> None:
        self.assertEqual(resolve_template("${A}", ({}, {"A": "x"})), "x")

    def test_layer_fallthrough_to_later_layer(self) -> None:
        self.assertEqual(resolve_template("${A}", [{}, {"A": "later"}]), "later")

    def test_empty_layer_list_gives_defaults_only(self) -> None:
        self.assertEqual(resolve_template("${A:-d}", []), "d")

    def test_reference_inside_layered_value_uses_all_layers(self) -> None:
        layers = [{"X": "${Y:-yy}"}, {"Y": "second"}]
        self.assertEqual(resolve_template("${X}", layers), "second")

    def test_same_name_twice_is_not_a_cycle(self) -> None:
        self.assertEqual(resolve_template("${A}-${A}", {"A": "z"}), "z-z")

    def test_max_depth_boundary_allows_chain(self) -> None:
        layers = {"A": "${B}", "B": "ok"}
        self.assertEqual(resolve_template("${A}", layers, max_depth=2), "ok")

    def test_default_max_depth_is_documented_value(self) -> None:
        self.assertEqual(DEFAULT_MAX_DEPTH, 32)


class TestExtractReferences(unittest.TestCase):
    def test_empty_template_has_no_references(self) -> None:
        self.assertEqual(extract_references(""), ())

    def test_sorted_and_unique(self) -> None:
        self.assertEqual(extract_references("${B}${A}${B}"), ("A", "B"))

    def test_includes_names_inside_defaults(self) -> None:
        self.assertEqual(extract_references("${A:-${C}}"), ("A", "C"))

    def test_literal_dollar_not_a_reference(self) -> None:
        self.assertEqual(extract_references("$A $$"), ())


class TestMissingAndCycles(unittest.TestCase):
    def test_missing_variable_raises(self) -> None:
        with self.assertRaises(EnvMissingError) as ctx:
            resolve_template("${NOPE}", {})
        self.assertEqual(ctx.exception.name, "NOPE")
        self.assertEqual(ctx.exception.chain, ())

    def test_missing_diagnostic_includes_reference_chain(self) -> None:
        layers = {"A": "${B}"}
        with self.assertRaises(EnvMissingError) as ctx:
            resolve_template("${A}", layers)
        self.assertEqual(ctx.exception.name, "B")
        self.assertEqual(ctx.exception.chain, ("A",))
        self.assertIn("'B'", str(ctx.exception))
        self.assertIn("A", str(ctx.exception))

    def test_missing_is_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("${NOPE}", {})

    def test_self_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_template("${A}", {"A": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_two_step_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_template("${A}", {"A": "${B}", "B": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))
        self.assertIn("A -> B -> A", str(ctx.exception))

    def test_cycle_excludes_leading_non_cyclic_prefix(self) -> None:
        layers = {"TOP": "${B}", "B": "${C}", "C": "${B}"}
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_template("${TOP}", layers)
        self.assertEqual(ctx.exception.cycle, ("B", "C", "B"))

    def test_cycle_through_default(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_template("${A:-${A}}", {})

    def test_cycle_through_default_when_unset(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_template("${A:-${B}}", {"B": "${A:-x}"})

    def test_cycle_is_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("${A}", {"A": "${A}"})

    def test_max_depth_exceeded(self) -> None:
        layers = {"A": "${B}", "B": "${C}", "C": "ok"}
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_template("${A}", layers, max_depth=2)
        self.assertNotIsInstance(ctx.exception, EnvCycleError)
        self.assertIn("max_depth", str(ctx.exception))


class TestSyntaxErrors(unittest.TestCase):
    def assert_syntax(self, template: str) -> None:
        with self.assertRaises(EnvSyntaxError):
            resolve_template(template, {})

    def test_unterminated_reference(self) -> None:
        self.assert_syntax("${A")

    def test_unterminated_default(self) -> None:
        self.assert_syntax("${A:-x")

    def test_unterminated_nested_default(self) -> None:
        self.assert_syntax("${A:-${B:-x}")

    def test_bare_open_is_unterminated(self) -> None:
        self.assert_syntax("${")

    def test_empty_name_rejected(self) -> None:
        self.assert_syntax("${}")

    def test_name_starting_with_digit_rejected(self) -> None:
        self.assert_syntax("${1A}")

    def test_name_with_dash_rejected(self) -> None:
        self.assert_syntax("${A-B}")

    def test_unsupported_operator_rejected(self) -> None:
        self.assert_syntax("${A-x}")

    def test_trailing_newline_name_rejected(self) -> None:
        self.assert_syntax("${A\n}")

    def test_placeholder_nesting_limit(self) -> None:
        template = "${A:-" * 40 + "x" + "}" * 40
        with self.assertRaises(EnvSyntaxError):
            resolve_template(template, {}, max_depth=5)

    def test_syntax_error_in_layer_value_surfaces(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            resolve_template("${A}", {"A": "${oops"})

    def test_extract_references_rejects_malformed(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            extract_references("${A")


class TestInvalidInputTypes(unittest.TestCase):
    def test_template_must_be_str(self) -> None:
        for bad in (None, b"${A}", 1, ["${A}"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_template(bad, {})  # type: ignore[arg-type]

    def test_str_subclass_template_rejected(self) -> None:
        class S(str):
            pass

        with self.assertRaises(TypeError):
            resolve_template(S("x"), {})

    def test_layers_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", None)  # type: ignore[arg-type]

    def test_layers_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", "A=1")  # type: ignore[arg-type]

    def test_layers_bad_element_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [{}, ["A"]])  # type: ignore[list-item]

    def test_layer_value_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("${A}", {"A": 1})  # type: ignore[dict-item]

    def test_layer_value_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("${A}", {"A": ["x"]})  # type: ignore[dict-item]

    def test_layer_key_must_be_str(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            resolve_template("x", {1: "a"})  # type: ignore[dict-item]

    def test_layer_key_tuple_rejected(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            resolve_template("x", {("A",): "a"})  # type: ignore[dict-item]

    def test_invalid_key_in_unused_layer_still_rejected(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            resolve_template("${A}", [{"A": "1"}, {"bad-key": "2"}])

    def test_invalid_value_in_unused_layer_still_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("${A}", [{"A": "1"}, {"Z": None}])  # type: ignore[dict-item]

    def test_key_with_trailing_newline_rejected(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            resolve_template("x", {"A\n": "1"})

    def test_max_depth_must_be_int(self) -> None:
        for bad in (None, "3", 2.0):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_template("x", {}, max_depth=bad)  # type: ignore[arg-type]

    def test_max_depth_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", {}, max_depth=True)  # type: ignore[arg-type]

    def test_max_depth_must_be_positive(self) -> None:
        for bad in (0, -1):
            with self.subTest(bad=bad), self.assertRaises(EnvResolveError):
                resolve_template("x", {}, max_depth=bad)

    def test_max_depth_huge_int_is_accepted(self) -> None:
        self.assertEqual(resolve_template("${A}", {"A": "v"}, max_depth=10**30), "v")


class TestResolveAll(unittest.TestCase):
    def test_empty_mapping_gives_empty_tuple(self) -> None:
        self.assertEqual(resolve_all({}, {}), ())

    def test_sorted_by_name(self) -> None:
        result = resolve_all({"ZED": "${A}", "ALPHA": "a", "MID": "m"}, {"A": "1"})
        self.assertEqual(
            result,
            (
                ResolvedVariable(name="ALPHA", value="a"),
                ResolvedVariable(name="MID", value="m"),
                ResolvedVariable(name="ZED", value="1"),
            ),
        )

    def test_order_independent_of_input_order(self) -> None:
        a = resolve_all({"B": "1", "A": "2"}, {})
        b = resolve_all({"A": "2", "B": "1"}, {})
        self.assertEqual(a, b)

    def test_first_failure_in_sorted_order(self) -> None:
        with self.assertRaises(EnvMissingError) as ctx:
            resolve_all({"B": "${Y}", "A": "${X}"}, {})
        self.assertEqual(ctx.exception.name, "X")

    def test_templates_must_be_mapping(self) -> None:
        for bad in (None, [("A", "1")], "A=1"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_all(bad, {})  # type: ignore[arg-type]

    def test_template_value_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_all({"A": 1}, {})  # type: ignore[dict-item]

    def test_template_key_must_be_identifier(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            resolve_all({"a-b": "1"}, {})

    def test_layers_validated_even_with_no_templates(self) -> None:
        with self.assertRaises(TypeError):
            resolve_all({}, [{"A": 1}])  # type: ignore[list-item]

    def test_max_depth_validated(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_all({"A": "x"}, {}, max_depth=0)

    def test_resolved_variable_is_frozen(self) -> None:
        item = ResolvedVariable(name="A", value="1")
        with self.assertRaises(AttributeError):
            item.value = "2"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
