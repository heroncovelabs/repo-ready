import unittest

from repo_ready.d30a_env_resolve_116 import (
    MAX_NESTING_DEPTH,
    EnvCycleError,
    EnvMissingKeyError,
    EnvRef,
    EnvResolution,
    EnvResolveError,
    EnvTemplateSyntaxError,
    parse_template,
    resolve_env,
    resolve_template,
)


class TestParseTemplate(unittest.TestCase):
    def test_plain_text_is_single_literal(self) -> None:
        self.assertEqual(parse_template("hello"), ("hello",))

    def test_empty_template_has_no_nodes(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_required_reference(self) -> None:
        self.assertEqual(parse_template("${A}"), (EnvRef("A", None),))

    def test_reference_with_default(self) -> None:
        self.assertEqual(parse_template("${A:-x}"), (EnvRef("A", ("x",)),))

    def test_empty_default_is_empty_template_not_none(self) -> None:
        self.assertEqual(parse_template("${A:-}"), (EnvRef("A", ()),))

    def test_nested_default_reference(self) -> None:
        self.assertEqual(
            parse_template("${A:-${B:-z}}"),
            (EnvRef("A", (EnvRef("B", ("z",)),)),),
        )

    def test_bare_dollar_is_literal(self) -> None:
        self.assertEqual(parse_template("cost $5 $ $$"), ("cost $5 $ $$",))

    def test_stray_close_brace_is_literal_at_top_level(self) -> None:
        self.assertEqual(parse_template("a}b"), ("a}b",))

    def test_adjacent_literal_and_reference(self) -> None:
        self.assertEqual(
            parse_template("x${A}y"),
            ("x", EnvRef("A", None), "y"),
        )

    def test_unterminated_reference_raises(self) -> None:
        with self.assertRaises(EnvTemplateSyntaxError) as ctx:
            parse_template("${A")
        self.assertEqual(ctx.exception.position, 3)

    def test_missing_name_raises(self) -> None:
        with self.assertRaises(EnvTemplateSyntaxError) as ctx:
            parse_template("${}")
        self.assertEqual(ctx.exception.position, 0)

    def test_name_starting_with_digit_raises(self) -> None:
        with self.assertRaises(EnvTemplateSyntaxError):
            parse_template("${1A}")

    def test_bad_separator_raises(self) -> None:
        with self.assertRaises(EnvTemplateSyntaxError):
            parse_template("${A-x}")

    def test_unterminated_default_raises(self) -> None:
        with self.assertRaises(EnvTemplateSyntaxError):
            parse_template("${A:-x")

    def test_unterminated_nested_default_raises(self) -> None:
        with self.assertRaises(EnvTemplateSyntaxError):
            parse_template("${A:-${B:-x}")

    def test_non_string_template_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_template(b"${A}")  # type: ignore[arg-type]

    def test_none_template_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_template(None)  # type: ignore[arg-type]


class TestResolveTemplate(unittest.TestCase):
    def test_literal_passthrough(self) -> None:
        self.assertEqual(resolve_template("plain"), "plain")

    def test_empty_template_gives_empty_string(self) -> None:
        self.assertEqual(resolve_template(""), "")

    def test_defined_name(self) -> None:
        self.assertEqual(resolve_template("${A}", [{"A": "1"}]), "1")

    def test_default_used_when_undefined(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}"), "fallback")

    def test_default_used_when_empty(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", [{"A": ""}]), "fallback")

    def test_defined_value_beats_default(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", [{"A": "x"}]), "x")

    def test_empty_default_resolves_to_empty(self) -> None:
        self.assertEqual(resolve_template("[${A:-}]"), "[]")

    def test_empty_value_without_default_is_kept(self) -> None:
        self.assertEqual(resolve_template("[${A}]", [{"A": ""}]), "[]")

    def test_later_layer_overrides_earlier(self) -> None:
        self.assertEqual(resolve_template("${A}", [{"A": "1"}, {"A": "2"}]), "2")

    def test_earlier_layer_kept_when_later_lacks_name(self) -> None:
        self.assertEqual(resolve_template("${A}", [{"A": "1"}, {"B": "2"}]), "1")

    def test_layered_reference_to_other_name(self) -> None:
        layers = [{"HOST": "db", "URL": "postgres://${HOST}/app"}]
        self.assertEqual(resolve_template("${URL}", layers), "postgres://db/app")

    def test_nested_default_is_resolved(self) -> None:
        self.assertEqual(resolve_template("${A:-${B:-deep}}", [{"B": "b"}]), "b")
        self.assertEqual(resolve_template("${A:-${B:-deep}}"), "deep")

    def test_nested_default_only_used_when_needed(self) -> None:
        self.assertEqual(resolve_template("${A:-${B}}", [{"A": "a"}]), "a")

    def test_missing_required_name_raises_with_context(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_template("${NOPE}")
        self.assertEqual(ctx.exception.missing, (("NOPE", "<template>"),))
        self.assertIn("NOPE", str(ctx.exception))

    def test_all_missing_names_are_reported_together(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_template("${B}${A}${B}")
        self.assertEqual(
            ctx.exception.missing,
            (("B", "<template>"), ("A", "<template>"), ("B", "<template>")),
        )

    def test_missing_name_inside_layered_value_names_referrer(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_template("${URL}", [{"URL": "http://${HOST}"}])
        self.assertEqual(ctx.exception.missing, (("HOST", "URL"),))

    def test_missing_name_with_default_is_not_an_error(self) -> None:
        self.assertEqual(resolve_template("${HOST:-localhost}"), "localhost")

    def test_direct_cycle_raises(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_template("${A}", [{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_indirect_cycle_reports_path(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_template("${A}", [{"A": "${B}", "B": "${C}", "C": "${B}"}])
        self.assertEqual(ctx.exception.cycle, ("B", "C", "B"))

    def test_self_reference_through_default_is_cycle(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_template("${A:-x}", [{"A": "${A:-y}"}])

    def test_cycle_error_is_resolve_error(self) -> None:
        self.assertTrue(issubclass(EnvCycleError, EnvResolveError))
        self.assertTrue(issubclass(EnvResolveError, ValueError))

    def test_deep_chain_within_limit_resolves(self) -> None:
        depth = MAX_NESTING_DEPTH - 1
        layer = {f"K{i}": "${K%d}" % (i + 1) for i in range(depth)}
        layer[f"K{depth}"] = "end"
        self.assertEqual(resolve_template("${K0}", [layer]), "end")

    def test_chain_beyond_limit_raises(self) -> None:
        depth = MAX_NESTING_DEPTH + 5
        layer = {f"K{i}": "${K%d}" % (i + 1) for i in range(depth)}
        layer[f"K{depth}"] = "end"
        with self.assertRaises(EnvResolveError):
            resolve_template("${K0}", [layer])

    def test_empty_layers_sequence(self) -> None:
        self.assertEqual(resolve_template("${A:-x}", []), "x")

    def test_layers_as_tuple(self) -> None:
        self.assertEqual(resolve_template("${A}", ({"A": "t"},)), "t")

    def test_malformed_template_raises_syntax_error(self) -> None:
        with self.assertRaises(EnvTemplateSyntaxError):
            resolve_template("${A", [{"A": "1"}])

    def test_non_string_template_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template(["${A}"], [{"A": "1"}])  # type: ignore[arg-type]

    def test_layers_as_string_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", "abc")  # type: ignore[arg-type]

    def test_layers_as_bytes_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", b"abc")  # type: ignore[arg-type]

    def test_layers_as_none_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", None)  # type: ignore[arg-type]

    def test_layer_not_mapping_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [["A", "1"]])  # type: ignore[list-item]

    def test_non_str_key_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [{1: "1"}])  # type: ignore[dict-item]

    def test_invalid_key_name_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            resolve_template("x", [{"BAD-NAME": "1"}])

    def test_empty_key_name_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            resolve_template("x", [{"": "1"}])

    def test_non_str_value_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [{"A": ["1"]}])  # type: ignore[dict-item]

    def test_none_value_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [{"A": None}])  # type: ignore[dict-item]

    def test_zero_value_is_type_error_not_coerced(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [{"A": 0}])  # type: ignore[dict-item]


class TestResolveEnv(unittest.TestCase):
    def test_empty_input_gives_empty_resolution(self) -> None:
        result = resolve_env()
        self.assertEqual(result, EnvResolution(values=()))
        self.assertEqual(result.as_dict(), {})

    def test_empty_layer_gives_empty_resolution(self) -> None:
        self.assertEqual(resolve_env([{}]).values, ())

    def test_values_sorted_by_name(self) -> None:
        result = resolve_env([{"ZED": "z", "ALPHA": "a", "MID": "m"}])
        self.assertEqual(result.values, (("ALPHA", "a"), ("MID", "m"), ("ZED", "z")))

    def test_output_is_deterministic_across_layer_insertion_order(self) -> None:
        first = resolve_env([{"B": "1", "A": "2"}])
        second = resolve_env([{"A": "2", "B": "1"}])
        self.assertEqual(first, second)

    def test_layers_merge_last_wins(self) -> None:
        result = resolve_env([{"A": "1", "B": "1"}, {"B": "2"}])
        self.assertEqual(result.as_dict(), {"A": "1", "B": "2"})

    def test_values_are_templates(self) -> None:
        result = resolve_env([{"HOST": "db", "URL": "postgres://${HOST}:${PORT:-5432}"}])
        self.assertEqual(result.as_dict(), {"HOST": "db", "URL": "postgres://db:5432", })

    def test_value_referencing_later_layer(self) -> None:
        result = resolve_env([{"URL": "http://${HOST}"}, {"HOST": "h"}])
        self.assertEqual(result.as_dict(), {"URL": "http://h", "HOST": "h"})

    def test_empty_default_in_value(self) -> None:
        self.assertEqual(resolve_env([{"A": "x${B:-}"}]).as_dict(), {"A": "x"})

    def test_keys_none_means_all(self) -> None:
        self.assertEqual(resolve_env([{"A": "1"}], keys=None).as_dict(), {"A": "1"})

    def test_keys_subset_only_resolves_requested(self) -> None:
        result = resolve_env([{"A": "1", "B": "${MISSING}"}], keys=["A"])
        self.assertEqual(result.values, (("A", "1"),))

    def test_keys_empty_sequence_resolves_nothing(self) -> None:
        self.assertEqual(resolve_env([{"A": "1"}], keys=[]).values, ())

    def test_keys_are_sorted_in_output(self) -> None:
        result = resolve_env([{"A": "1", "B": "2"}], keys=("B", "A"))
        self.assertEqual(result.values, (("A", "1"), ("B", "2")))

    def test_requested_undefined_key_is_missing(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env([{"A": "1"}], keys=["A", "NOPE"])
        self.assertEqual(ctx.exception.missing, (("NOPE", "<request>"),))

    def test_missing_references_reported_with_referrer(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env([{"A": "${X}", "B": "${Y}"}])
        self.assertEqual(ctx.exception.missing, (("X", "A"), ("Y", "B")))

    def test_missing_reference_with_default_not_reported(self) -> None:
        self.assertEqual(resolve_env([{"A": "${X:-ok}"}]).as_dict(), {"A": "ok"})

    def test_cycle_detected_in_full_resolution(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "${B}", "B": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_cycle_outside_requested_keys_is_not_visited(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${A}", "C": "ok"}], keys=["C"])
        self.assertEqual(result.as_dict(), {"C": "ok"})

    def test_malformed_value_raises_syntax_error(self) -> None:
        with self.assertRaises(EnvTemplateSyntaxError):
            resolve_env([{"A": "${"}])

    def test_resolution_is_frozen(self) -> None:
        result = resolve_env([{"A": "1"}])
        with self.assertRaises(AttributeError):
            result.values = ()  # type: ignore[misc]

    def test_keys_as_string_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": "1"}], keys="A")  # type: ignore[arg-type]

    def test_keys_as_bytes_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": "1"}], keys=b"A")  # type: ignore[arg-type]

    def test_keys_as_set_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": "1"}], keys={"A"})  # type: ignore[arg-type]

    def test_key_non_str_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": "1"}], keys=[["A"]])  # type: ignore[list-item]

    def test_key_invalid_name_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env([{"A": "1"}], keys=["A B"])

    def test_duplicate_keys_are_value_error(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env([{"A": "1"}], keys=["A", "A"])

    def test_layers_none_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env(None)  # type: ignore[arg-type]

    def test_layers_non_mapping_entry_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env(["A=1"])  # type: ignore[list-item]

    def test_layer_value_non_str_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": 1}])  # type: ignore[dict-item]

    def test_layer_bad_key_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env([{"1BAD": "x"}])

    def test_bad_layer_is_rejected_even_if_not_referenced(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": "1"}, {"UNUSED": 5}], keys=["A"])  # type: ignore[dict-item]

    def test_resolution_errors_are_value_errors(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env([{"A": "${A}"}])


if __name__ == "__main__":
    unittest.main()
