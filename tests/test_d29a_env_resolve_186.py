import unittest

from repo_ready.d29a_env_resolve_186 import (
    DEFAULT_MAX_DEPTH,
    EnvCycleError,
    EnvInputError,
    EnvMissingKeyError,
    EnvResolveError,
    EnvSyntaxError,
    Reference,
    merge_layers,
    parse_template,
    resolve_environment,
    resolve_template,
)


class ParseTemplateTests(unittest.TestCase):
    def test_plain_text_is_one_segment(self) -> None:
        self.assertEqual(parse_template("hello"), ("hello",))

    def test_empty_template_has_no_segments(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_plain_reference(self) -> None:
        self.assertEqual(parse_template("${A}"), (Reference("A"),))

    def test_default_reference(self) -> None:
        self.assertEqual(parse_template("${A:-x}"), (Reference("A", ("x",)),))

    def test_empty_default_is_present_but_empty(self) -> None:
        self.assertEqual(parse_template("${A:-}"), (Reference("A", ()),))

    def test_nested_default(self) -> None:
        self.assertEqual(
            parse_template("${A:-${B:-z}}"),
            (Reference("A", (Reference("B", ("z",)),)),),
        )

    def test_bare_dollar_is_literal(self) -> None:
        self.assertEqual(parse_template("$HOME $"), ("$HOME $",))

    def test_closing_brace_outside_reference_is_literal(self) -> None:
        self.assertEqual(parse_template("a}b"), ("a}b",))

    def test_unterminated_reference_raises(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            parse_template("${A")

    def test_unterminated_default_raises(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            parse_template("${A:-x")

    def test_unterminated_nested_default_raises(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            parse_template("${A:-${B:-x}")

    def test_invalid_name_raises(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            parse_template("${1A}")

    def test_empty_name_raises(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            parse_template("${}")

    def test_garbage_after_name_raises(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            parse_template("${A-x}")

    def test_non_string_template_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_template(b"${A}")  # type: ignore[arg-type]

    def test_none_template_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_template(None)  # type: ignore[arg-type]


class ResolveTemplateTests(unittest.TestCase):
    def test_no_references_returns_text(self) -> None:
        self.assertEqual(resolve_template("plain", {}), "plain")

    def test_empty_template_returns_empty(self) -> None:
        self.assertEqual(resolve_template("", {}), "")

    def test_simple_substitution(self) -> None:
        self.assertEqual(resolve_template("x=${A}!", {"A": "1"}), "x=1!")

    def test_default_used_when_unset(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", {}), "fallback")

    def test_value_wins_over_default(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", {"A": "v"}), "v")

    def test_empty_value_uses_default_for_colon_form(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", {"A": ""}), "fallback")

    def test_empty_value_kept_for_plain_form(self) -> None:
        self.assertEqual(resolve_template("[${A}]", {"A": ""}), "[]")

    def test_empty_default_gives_empty_string(self) -> None:
        self.assertEqual(resolve_template("[${A:-}]", {}), "[]")

    def test_layered_default_chain(self) -> None:
        self.assertEqual(resolve_template("${A:-${B:-${C:-end}}}", {"C": "c"}), "c")

    def test_default_falls_through_to_last_level(self) -> None:
        self.assertEqual(resolve_template("${A:-${B:-end}}", {}), "end")

    def test_value_is_itself_a_template(self) -> None:
        env = {"A": "${B}-suffix", "B": "b"}
        self.assertEqual(resolve_template("${A}", env), "b-suffix")

    def test_value_template_uses_default(self) -> None:
        env = {"A": "${B:-dflt}"}
        self.assertEqual(resolve_template("${A}", env), "dflt")

    def test_missing_plain_reference_raises(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_template("${NOPE}", {})
        self.assertEqual(ctx.exception.name, "NOPE")
        self.assertEqual(ctx.exception.chain, ())

    def test_missing_nested_reports_chain(self) -> None:
        env = {"A": "${B}"}
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_template("${A}", env)
        self.assertEqual(ctx.exception.name, "B")
        self.assertEqual(ctx.exception.chain, ("A",))
        self.assertIn("A -> ", str(ctx.exception).replace("(while expanding A", "A -> "))

    def test_missing_message_names_variable_not_value(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_template("${MISSING}", {"OTHER": "secret-value"})
        self.assertIn("MISSING", str(ctx.exception))
        self.assertNotIn("secret-value", str(ctx.exception))

    def test_self_reference_is_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_template("${A}", {"A": "${A}"})
        self.assertEqual(ctx.exception.chain, ("A", "A"))

    def test_two_step_cycle_reports_path(self) -> None:
        env = {"A": "${B}", "B": "${A}"}
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_template("${A}", env)
        self.assertEqual(ctx.exception.chain, ("A", "B", "A"))

    def test_cycle_through_default_is_detected(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_template("${A:-${A}}", {})

    def test_repeated_reference_is_not_a_cycle(self) -> None:
        env = {"A": "x"}
        self.assertEqual(resolve_template("${A}${A}", env), "xx")

    def test_diamond_is_not_a_cycle(self) -> None:
        env = {"A": "${B}${C}", "B": "${D}", "C": "${D}", "D": "d"}
        self.assertEqual(resolve_template("${A}", env), "dd")

    def test_depth_limit_enforced(self) -> None:
        env = {f"V{i}": f"${{V{i + 1}}}" for i in range(10)}
        env["V10"] = "end"
        self.assertEqual(resolve_template("${V0}", env), "end")
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_template("${V0}", env, max_depth=5)
        self.assertNotIsInstance(ctx.exception, EnvCycleError)
        self.assertEqual(DEFAULT_MAX_DEPTH, 32)

    def test_max_depth_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", {}, max_depth=2.0)  # type: ignore[arg-type]

    def test_max_depth_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", {}, max_depth=True)  # type: ignore[arg-type]

    def test_max_depth_zero_rejected(self) -> None:
        with self.assertRaises(EnvInputError):
            resolve_template("x", {}, max_depth=0)

    def test_malformed_template_raises_syntax_error(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            resolve_template("${A", {})

    def test_malformed_value_raises_syntax_error(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            resolve_template("${A}", {"A": "${B"})

    def test_non_string_template_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template(["${A}"], {})  # type: ignore[arg-type]

    def test_str_subclass_template_is_rejected(self) -> None:
        class Tpl(str):
            pass

        with self.assertRaises(TypeError):
            resolve_template(Tpl("${A}"), {"A": "v"})


class LayerTests(unittest.TestCase):
    def test_later_layer_overrides_earlier(self) -> None:
        layers = [{"A": "1", "B": "b"}, {"A": "2"}]
        self.assertEqual(resolve_template("${A}${B}", layers), "2b")

    def test_single_mapping_accepted(self) -> None:
        self.assertEqual(resolve_template("${A}", {"A": "x"}), "x")

    def test_tuple_of_layers_accepted(self) -> None:
        self.assertEqual(resolve_template("${A}", ({"A": "x"},)), "x")

    def test_empty_layer_list_is_valid(self) -> None:
        self.assertEqual(resolve_template("${A:-d}", []), "d")

    def test_empty_layer_list_missing_key(self) -> None:
        with self.assertRaises(EnvMissingKeyError):
            resolve_template("${A}", [])

    def test_layers_as_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("${A}", "A=1")  # type: ignore[arg-type]

    def test_layers_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("${A}", None)  # type: ignore[arg-type]

    def test_non_mapping_layer_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("${A}", [{"A": "1"}, ["A", "2"]])  # type: ignore[list-item]

    def test_unreferenced_bad_record_still_rejected(self) -> None:
        with self.assertRaises(EnvInputError):
            resolve_template("plain", [{"A": "1"}, {"B": 2}])  # type: ignore[dict-item]

    def test_bad_key_rejected_even_if_unused(self) -> None:
        with self.assertRaises(EnvInputError):
            resolve_template("plain", {"bad-name": "1"})

    def test_non_str_key_rejected(self) -> None:
        with self.assertRaises(EnvInputError):
            resolve_template("plain", {1: "1"})  # type: ignore[dict-item]

    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(EnvInputError):
            resolve_template("plain", {"": "1"})

    def test_key_with_leading_digit_rejected(self) -> None:
        with self.assertRaises(EnvInputError):
            resolve_template("plain", {"1A": "1"})

    def test_non_str_value_rejected(self) -> None:
        with self.assertRaises(EnvInputError):
            resolve_template("plain", {"A": 1})  # type: ignore[dict-item]

    def test_list_value_rejected_without_hashing(self) -> None:
        with self.assertRaises(EnvInputError):
            resolve_template("plain", {"A": ["x"]})  # type: ignore[dict-item]

    def test_none_value_rejected(self) -> None:
        with self.assertRaises(EnvInputError):
            resolve_template("plain", {"A": None})  # type: ignore[dict-item]

    def test_merge_layers_sorted_output(self) -> None:
        self.assertEqual(
            list(merge_layers([{"C": "3", "A": "1"}, {"B": "2"}])),
            ["A", "B", "C"],
        )

    def test_merge_layers_empty(self) -> None:
        self.assertEqual(merge_layers([]), {})

    def test_merge_layers_returns_new_dict(self) -> None:
        source = {"A": "1"}
        merged = merge_layers(source)
        merged["A"] = "changed"
        self.assertEqual(source, {"A": "1"})


class ResolveEnvironmentTests(unittest.TestCase):
    def test_empty_environment(self) -> None:
        self.assertEqual(resolve_environment({}), {})

    def test_empty_layers_list(self) -> None:
        self.assertEqual(resolve_environment([]), {})

    def test_values_resolved_and_sorted(self) -> None:
        env = {"Z": "${A}", "A": "a", "M": "${A:-x}-${Z}"}
        result = resolve_environment(env)
        self.assertEqual(list(result), ["A", "M", "Z"])
        self.assertEqual(result, {"A": "a", "M": "a-a", "Z": "a"})

    def test_layers_merged_before_resolving(self) -> None:
        result = resolve_environment([{"A": "${B}", "B": "old"}, {"B": "new"}])
        self.assertEqual(result, {"A": "new", "B": "new"})

    def test_cycle_anywhere_is_reported(self) -> None:
        env = {"OK": "fine", "X": "${Y}", "Y": "${X}"}
        with self.assertRaises(EnvCycleError):
            resolve_environment(env)

    def test_missing_reference_reported(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_environment({"A": "${NOPE}"})
        self.assertEqual(ctx.exception.name, "NOPE")
        self.assertEqual(ctx.exception.chain, ("A",))

    def test_malformed_value_reported(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            resolve_environment({"A": "${"})

    def test_invalid_record_rejected(self) -> None:
        with self.assertRaises(EnvInputError):
            resolve_environment({"A": 1})  # type: ignore[dict-item]

    def test_max_depth_checked(self) -> None:
        with self.assertRaises(EnvInputError):
            resolve_environment({}, max_depth=0)

    def test_max_depth_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            resolve_environment({}, max_depth="3")  # type: ignore[arg-type]

    def test_layers_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            resolve_environment(42)  # type: ignore[arg-type]

    def test_deterministic_across_insertion_order(self) -> None:
        a = resolve_environment({"B": "${A}", "A": "x"})
        b = resolve_environment({"A": "x", "B": "${A}"})
        self.assertEqual(a, b)
        self.assertEqual(list(a), list(b))


class ErrorHierarchyTests(unittest.TestCase):
    def test_all_errors_are_value_errors(self) -> None:
        for cls in (EnvInputError, EnvSyntaxError, EnvMissingKeyError, EnvCycleError):
            self.assertTrue(issubclass(cls, EnvResolveError))
            self.assertTrue(issubclass(cls, ValueError))

    def test_reference_is_frozen(self) -> None:
        ref = Reference("A")
        with self.assertRaises(AttributeError):
            ref.name = "B"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
