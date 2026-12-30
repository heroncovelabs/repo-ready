import unittest

from repo_ready.d30b_env_resolve_106 import (
    DEFAULT_MAX_DEPTH,
    CyclicReferenceError,
    EnvResolveError,
    Literal,
    MissingVariableError,
    Reference,
    ResolvedEnv,
    missing_keys,
    parse_template,
    resolve_all,
    resolve_template,
)


class ParseTemplateTests(unittest.TestCase):
    def test_empty_template_has_no_parts(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_plain_text_is_one_literal(self) -> None:
        self.assertEqual(parse_template("plain"), (Literal("plain"),))

    def test_bare_reference(self) -> None:
        self.assertEqual(parse_template("${HOME}"), (Reference("HOME"),))

    def test_reference_with_default(self) -> None:
        self.assertEqual(
            parse_template("${PORT:-8080}"),
            (Reference("PORT", (Literal("8080"),)),),
        )

    def test_empty_default_is_distinct_from_no_default(self) -> None:
        self.assertEqual(parse_template("${A:-}"), (Reference("A", ()),))
        self.assertEqual(parse_template("${A}"), (Reference("A", None),))

    def test_literal_text_around_reference_is_kept_in_order(self) -> None:
        self.assertEqual(
            parse_template("x${A}y"),
            (Literal("x"), Reference("A"), Literal("y")),
        )

    def test_dollar_without_brace_is_literal(self) -> None:
        self.assertEqual(parse_template("$HOME $"), (Literal("$HOME $"),))

    def test_closing_brace_outside_reference_is_literal(self) -> None:
        self.assertEqual(parse_template("a}b"), (Literal("a}b"),))

    def test_nested_reference_in_default(self) -> None:
        self.assertEqual(
            parse_template("${A:-${B:-z}}"),
            (Reference("A", (Reference("B", (Literal("z"),)),)),),
        )

    def test_nested_default_may_contain_plain_text(self) -> None:
        self.assertEqual(
            parse_template("${A:-pre-${B}-post}"),
            (
                Reference(
                    "A",
                    (Literal("pre-"), Reference("B"), Literal("-post")),
                ),
            ),
        )

    def test_name_may_start_with_underscore(self) -> None:
        self.assertEqual(parse_template("${_X1}"), (Reference("_X1"),))

    def test_rejects_non_str_template(self) -> None:
        for bad in (None, b"${A}", 1, ["${A}"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    parse_template(bad)  # type: ignore[arg-type]

    def test_unterminated_reference_is_an_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            parse_template("${A")

    def test_unterminated_default_is_an_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            parse_template("${A:-b")

    def test_unterminated_nested_default_is_an_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            parse_template("${A:-${B}")

    def test_empty_name_is_an_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            parse_template("${}")

    def test_name_starting_with_digit_is_an_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            parse_template("${1A}")

    def test_name_with_hyphen_is_an_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            parse_template("${A-B}")

    def test_single_dash_default_is_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            parse_template("${A-b}")

    def test_trailing_newline_in_name_is_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            parse_template("${A\n}")


class ResolveTemplateTests(unittest.TestCase):
    def test_empty_template_resolves_to_empty_string(self) -> None:
        self.assertEqual(resolve_template("", []), "")

    def test_literal_only_needs_no_layers(self) -> None:
        self.assertEqual(resolve_template("hello", ()), "hello")

    def test_reference_reads_first_layer(self) -> None:
        self.assertEqual(resolve_template("${A}", [{"A": "1"}]), "1")

    def test_first_layer_wins_over_later_layers(self) -> None:
        layers = [{"A": "top"}, {"A": "bottom", "B": "b"}]
        self.assertEqual(resolve_template("${A}-${B}", layers), "top-b")

    def test_default_used_when_absent(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", [{}]), "fallback")

    def test_default_used_when_value_is_empty(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", [{"A": ""}]), "fallback")

    def test_default_not_used_when_value_is_present(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", [{"A": "x"}]), "x")

    def test_empty_default_yields_empty_string(self) -> None:
        self.assertEqual(resolve_template("[${A:-}]", []), "[]")

    def test_empty_value_without_default_is_empty_not_missing(self) -> None:
        self.assertEqual(resolve_template("[${A}]", [{"A": ""}]), "[]")

    def test_value_is_itself_a_template(self) -> None:
        layers = [{"A": "${B}/x"}, {"B": "base"}]
        self.assertEqual(resolve_template("${A}", layers), "base/x")

    def test_layered_chain_of_references(self) -> None:
        layers = [{"A": "${B}", "B": "${C}", "C": "end"}]
        self.assertEqual(resolve_template("${A}", layers), "end")

    def test_default_can_reference_other_variable(self) -> None:
        layers = [{"HOST": "example"}]
        self.assertEqual(resolve_template("${PORT:-${HOST}}", layers), "example")

    def test_nested_default_chain(self) -> None:
        self.assertEqual(resolve_template("${A:-${B:-${C:-z}}}", [{}]), "z")

    def test_default_reference_is_only_checked_when_used(self) -> None:
        self.assertEqual(resolve_template("${A:-ok}", [{"A": "set"}]), "set")

    def test_value_with_default_reference_resolves(self) -> None:
        layers = [{"A": "${B:-inner}"}]
        self.assertEqual(resolve_template("${A}", layers), "inner")

    def test_value_text_is_not_reexpanded_as_literal(self) -> None:
        # A value containing "$" but not a reference stays verbatim.
        self.assertEqual(resolve_template("${A}", [{"A": "$HOME}"}]), "$HOME}")

    def test_missing_variable_raises_with_name(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_template("${NOPE}", [{"A": "1"}])
        self.assertEqual(ctx.exception.name, "NOPE")
        self.assertEqual(ctx.exception.path, ())

    def test_missing_variable_path_names_referrers(self) -> None:
        layers = [{"A": "${B}"}]
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_template("${A}", layers)
        self.assertEqual(ctx.exception.name, "B")
        self.assertEqual(ctx.exception.path, ("A",))
        self.assertIn("(referenced via A)", str(ctx.exception))

    def test_missing_variable_is_an_env_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("${NOPE}", [])

    def test_direct_self_reference_is_cycle(self) -> None:
        with self.assertRaises(CyclicReferenceError) as ctx:
            resolve_template("${A}", [{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_self_reference_with_default_is_still_cycle(self) -> None:
        with self.assertRaises(CyclicReferenceError):
            resolve_template("${A}", [{"A": "${A:-x}"}])

    def test_indirect_cycle_reports_full_chain(self) -> None:
        layers = [{"A": "${B}", "B": "${C}", "C": "${A}"}]
        with self.assertRaises(CyclicReferenceError) as ctx:
            resolve_template("${A}", layers)
        self.assertEqual(ctx.exception.cycle, ("A", "B", "C", "A"))

    def test_cycle_not_on_path_is_not_reported(self) -> None:
        layers = [{"A": "${B}", "B": "x", "C": "${C}"}]
        self.assertEqual(resolve_template("${A}", layers), "x")

    def test_repeated_non_cyclic_reference_is_allowed(self) -> None:
        layers = [{"A": "${B}${B}", "B": "ab"}]
        self.assertEqual(resolve_template("${A}", layers), "abab")

    def test_cycle_error_is_an_env_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("${A}", [{"A": "${A}"}])

    def test_malformed_layer_value_is_an_error_when_used(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("${A}", [{"A": "${unterminated"}])

    def test_max_depth_limits_chain_length(self) -> None:
        layers = [{"A": "${B}", "B": "${C}", "C": "end"}]
        self.assertEqual(resolve_template("${A}", layers, max_depth=3), "end")
        with self.assertRaises(EnvResolveError):
            resolve_template("${A}", layers, max_depth=2)

    def test_default_max_depth_handles_long_chain(self) -> None:
        layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(DEFAULT_MAX_DEPTH - 1)}]
        layers[0][f"V{DEFAULT_MAX_DEPTH - 1}"] = "bottom"
        self.assertEqual(resolve_template("${V0}", layers), "bottom")

    def test_default_max_depth_rejects_longer_chain(self) -> None:
        layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(DEFAULT_MAX_DEPTH + 5)}]
        layers[0][f"V{DEFAULT_MAX_DEPTH + 5}"] = "bottom"
        with self.assertRaises(EnvResolveError):
            resolve_template("${V0}", layers)

    def test_rejects_non_str_template(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template(None, [])  # type: ignore[arg-type]

    def test_rejects_str_as_layers(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", "abc")  # type: ignore[arg-type]

    def test_rejects_dict_as_layers(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", {"A": "1"})  # type: ignore[arg-type]

    def test_rejects_none_as_layers(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", None)  # type: ignore[arg-type]

    def test_rejects_non_mapping_layer(self) -> None:
        for bad in (["A", "1"], "A=1", None, 3):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    resolve_template("x", [bad])  # type: ignore[list-item]

    def test_rejects_non_str_key(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [{1: "a"}])  # type: ignore[dict-item]

    def test_rejects_non_str_value(self) -> None:
        for bad in (None, 1, b"x", ["x"], True):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    resolve_template("x", [{"A": bad}])  # type: ignore[dict-item]

    def test_rejects_invalid_key_name(self) -> None:
        for bad in ("", "1A", "A-B", "A\n", "A B"):
            with self.subTest(bad=bad):
                with self.assertRaises(EnvResolveError):
                    resolve_template("x", [{bad: "v"}])

    def test_shadowed_malformed_record_is_still_rejected(self) -> None:
        # The later record cannot change the result, but it is still validated.
        with self.assertRaises(TypeError):
            resolve_template("${A}", [{"A": "1"}, {"A": 2}])  # type: ignore[dict-item]

    def test_unused_malformed_record_is_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("plain", [{"A": "1"}, {"bad key": "v"}])

    def test_rejects_non_int_max_depth(self) -> None:
        for bad in (True, 2.0, "3", None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    resolve_template("x", [], max_depth=bad)  # type: ignore[arg-type]

    def test_rejects_non_positive_max_depth(self) -> None:
        for bad in (0, -1):
            with self.subTest(bad=bad):
                with self.assertRaises(EnvResolveError):
                    resolve_template("x", [], max_depth=bad)

    def test_validation_happens_before_resolution(self) -> None:
        # A bad record is reported even though the template is a plain literal.
        with self.assertRaises(TypeError):
            resolve_template("x", [{"A": 1}])  # type: ignore[dict-item]


class MissingKeysTests(unittest.TestCase):
    def test_no_references_means_no_missing_keys(self) -> None:
        self.assertEqual(missing_keys("plain", []), ())

    def test_reports_absent_required_names_sorted_unique(self) -> None:
        self.assertEqual(missing_keys("${Z}${A}${Z}", [{}]), ("A", "Z"))

    def test_present_names_are_not_reported(self) -> None:
        self.assertEqual(missing_keys("${A}${B}", [{"A": "1"}]), ("B",))

    def test_names_with_defaults_are_not_reported(self) -> None:
        self.assertEqual(missing_keys("${A:-x}", []), ())

    def test_missing_name_in_default_of_absent_variable_is_reported(self) -> None:
        self.assertEqual(missing_keys("${A:-${B}}", []), ("B",))

    def test_default_of_present_variable_is_not_inspected(self) -> None:
        self.assertEqual(missing_keys("${A:-${B}}", [{"A": "1"}]), ())

    def test_missing_name_through_layered_value_is_reported(self) -> None:
        self.assertEqual(missing_keys("${A}", [{"A": "${B}"}]), ("B",))

    def test_cycle_still_raises(self) -> None:
        with self.assertRaises(CyclicReferenceError):
            missing_keys("${A}", [{"A": "${A}"}])

    def test_rejects_non_str_template(self) -> None:
        with self.assertRaises(TypeError):
            missing_keys(None, [])  # type: ignore[arg-type]

    def test_rejects_malformed_layers(self) -> None:
        with self.assertRaises(TypeError):
            missing_keys("${A}", [{"A": None}])  # type: ignore[dict-item]


class ResolveAllTests(unittest.TestCase):
    def test_empty_layers_give_empty_result(self) -> None:
        self.assertEqual(resolve_all([]), ResolvedEnv(()))

    def test_empty_layer_gives_empty_result(self) -> None:
        self.assertEqual(resolve_all([{}]).values, ())

    def test_values_sorted_by_name(self) -> None:
        result = resolve_all([{"B": "2", "A": "1", "C": "3"}])
        self.assertEqual(result.values, (("A", "1"), ("B", "2"), ("C", "3")))

    def test_merged_layers_first_wins(self) -> None:
        result = resolve_all([{"A": "top"}, {"A": "bottom", "B": "b"}])
        self.assertEqual(result.as_dict(), {"A": "top", "B": "b"})

    def test_values_are_resolved(self) -> None:
        result = resolve_all([{"A": "${B}!", "B": "${C:-hi}"}])
        self.assertEqual(result.as_dict(), {"A": "hi!", "B": "hi"})

    def test_cycle_in_any_variable_raises(self) -> None:
        with self.assertRaises(CyclicReferenceError):
            resolve_all([{"OK": "1", "A": "${B}", "B": "${A}"}])

    def test_missing_reference_in_any_variable_raises(self) -> None:
        with self.assertRaises(MissingVariableError):
            resolve_all([{"A": "${NOPE}"}])

    def test_resolved_env_is_frozen(self) -> None:
        result = resolve_all([{"A": "1"}])
        with self.assertRaises(AttributeError):
            result.values = ()  # type: ignore[misc]

    def test_repeated_calls_are_deterministic(self) -> None:
        layers = [{"B": "${A}", "A": "x", "C": "${B}${A}"}]
        self.assertEqual(resolve_all(layers), resolve_all(layers))

    def test_rejects_non_list_layers(self) -> None:
        with self.assertRaises(TypeError):
            resolve_all({"A": "1"})  # type: ignore[arg-type]

    def test_rejects_non_mapping_layer(self) -> None:
        with self.assertRaises(TypeError):
            resolve_all([None])  # type: ignore[list-item]

    def test_rejects_invalid_key(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_all([{"": "1"}])

    def test_rejects_bool_max_depth(self) -> None:
        with self.assertRaises(TypeError):
            resolve_all([], max_depth=True)  # type: ignore[arg-type]


class ErrorShapeTests(unittest.TestCase):
    def test_missing_error_message_names_variable(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_template("${MISSING_ONE}", [])
        self.assertIn("MISSING_ONE", str(ctx.exception))

    def test_cycle_error_message_shows_chain(self) -> None:
        with self.assertRaises(CyclicReferenceError) as ctx:
            resolve_template("${A}", [{"A": "${B}", "B": "${A}"}])
        self.assertEqual(str(ctx.exception), "cyclic reference: A -> B -> A")

    def test_all_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(EnvResolveError, ValueError))
        self.assertTrue(issubclass(MissingVariableError, EnvResolveError))
        self.assertTrue(issubclass(CyclicReferenceError, EnvResolveError))


if __name__ == "__main__":
    unittest.main()
