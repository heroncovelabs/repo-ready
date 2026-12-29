import unittest

from repo_ready.d29a_env_resolve_076 import (
    DEFAULT_MAX_DEPTH,
    MAX_DEPTH_LIMIT,
    EnvCycleError,
    EnvLookupDiagnostic,
    EnvMissingKeyError,
    EnvTemplateError,
    expand_template,
    resolve_env,
)


class TestResolveEnvHappyPath(unittest.TestCase):
    def test_empty_templates_return_empty_dict(self) -> None:
        self.assertEqual(resolve_env({}), {})

    def test_empty_template_string_resolves_to_empty(self) -> None:
        self.assertEqual(resolve_env({"A": ""}), {"A": ""})

    def test_literal_text_is_kept(self) -> None:
        self.assertEqual(resolve_env({"A": "plain/text"}), {"A": "plain/text"})

    def test_default_used_when_unset(self) -> None:
        self.assertEqual(resolve_env({"A": "${B:-fallback}"}), {"A": "fallback"})

    def test_empty_default_is_allowed(self) -> None:
        self.assertEqual(resolve_env({"A": "x${B:-}y"}), {"A": "xy"})

    def test_templates_reference_each_other(self) -> None:
        result = resolve_env({"A": "${B}-${C:-c}", "B": "b", "C": "${B}"})
        self.assertEqual(result, {"A": "b-b", "B": "b", "C": "b"})

    def test_output_is_sorted_by_key(self) -> None:
        result = resolve_env({"Z": "1", "M": "2", "A": "3"})
        self.assertEqual(list(result), ["A", "M", "Z"])

    def test_layers_first_wins(self) -> None:
        top = {"HOST": "top"}
        bottom = {"HOST": "bottom", "PORT": "80"}
        result = resolve_env({"URL": "${HOST}:${PORT}"}, [top, bottom])
        self.assertEqual(result, {"URL": "top:80"})

    def test_layer_value_is_expanded(self) -> None:
        result = resolve_env({"A": "${B}"}, [{"B": "${C:-deep}"}])
        self.assertEqual(result, {"A": "deep"})

    def test_templates_shadow_layers(self) -> None:
        result = resolve_env({"A": "from-templates"}, [{"A": "from-layer"}])
        self.assertEqual(result, {"A": "from-templates"})

    def test_none_layers_means_no_layers(self) -> None:
        self.assertEqual(resolve_env({"A": "x"}, None), {"A": "x"})

    def test_empty_layers_sequence_is_allowed(self) -> None:
        self.assertEqual(resolve_env({"A": "x"}, []), {"A": "x"})
        self.assertEqual(resolve_env({"A": "x"}, ()), {"A": "x"})

    def test_nested_default_is_expanded(self) -> None:
        self.assertEqual(resolve_env({"A": "${B:-${C:-inner}}"}), {"A": "inner"})

    def test_bare_dollar_and_brace_are_literal(self) -> None:
        self.assertEqual(resolve_env({"A": "$5 } $ {x}"}), {"A": "$5 } $ {x}"})

    def test_default_containing_colon_and_dash(self) -> None:
        self.assertEqual(resolve_env({"A": "${B:-a:-b}"}), {"A": "a:-b"})

    def test_set_layer_value_empty_string_counts_as_set(self) -> None:
        self.assertEqual(resolve_env({"A": "${B:-d}"}, [{"B": ""}]), {"A": ""})

    def test_is_deterministic(self) -> None:
        templates = {"B": "${A:-x}", "A": "1"}
        self.assertEqual(resolve_env(templates), resolve_env(templates))

    def test_does_not_mutate_inputs(self) -> None:
        templates = {"A": "${B}"}
        layers = [{"B": "x"}]
        resolve_env(templates, layers)
        self.assertEqual(templates, {"A": "${B}"})
        self.assertEqual(layers, [{"B": "x"}])


class TestExpandTemplate(unittest.TestCase):
    def test_expands_single_template(self) -> None:
        self.assertEqual(expand_template("${A:-z}-${B}", [{"B": "b"}]), "z-b")

    def test_empty_template(self) -> None:
        self.assertEqual(expand_template(""), "")

    def test_missing_raises_with_referrer_top_level(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            expand_template("${NOPE}")
        self.assertEqual(ctx.exception.keys, ("NOPE",))
        self.assertEqual(ctx.exception.missing[0].referenced_by, ("<template>",))

    def test_wrong_template_type_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            expand_template(None)  # type: ignore[arg-type]

    def test_wrong_layers_type_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            expand_template("x", "not-a-sequence")  # type: ignore[arg-type]


class TestCycleDetection(unittest.TestCase):
    def test_direct_self_reference(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"A": "${A}"})
        self.assertEqual(ctx.exception.path, ("A", "A"))

    def test_two_name_cycle_reports_path(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"A": "${B}", "B": "${A}"})
        self.assertEqual(ctx.exception.path, ("A", "B", "A"))
        self.assertIn("A -> B -> A", str(ctx.exception))

    def test_cycle_through_layer(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env({"A": "${B}"}, [{"B": "${C}"}, {"C": "${B}"}])

    def test_cycle_through_default_of_own_name(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env({"A": "${A:-x}"})

    def test_cycle_not_triggered_by_repeated_non_recursive_use(self) -> None:
        self.assertEqual(resolve_env({"A": "${B}${B}", "B": "x"}), {"A": "xx", "B": "x"})

    def test_unreferenced_layer_self_reference_is_not_an_error(self) -> None:
        self.assertEqual(resolve_env({"A": "x"}, [{"B": "${B}"}]), {"A": "x"})

    def test_cycle_error_is_template_error(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A": "${A}"})


class TestMissingKeyDiagnostics(unittest.TestCase):
    def test_missing_key_message_and_keys(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env({"URL": "${HOST}:${PORT}"})
        self.assertEqual(ctx.exception.keys, ("HOST", "PORT"))
        self.assertIn("HOST (referenced by URL)", str(ctx.exception))

    def test_all_missing_collected_and_sorted(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env({"B": "${Z}", "A": "${M}${Z}"})
        self.assertEqual(ctx.exception.keys, ("M", "Z"))
        self.assertEqual(
            ctx.exception.missing,
            (
                EnvLookupDiagnostic("M", ("A",)),
                EnvLookupDiagnostic("Z", ("A", "B")),
            ),
        )

    def test_missing_in_default_chain_reported(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env({"A": "${B:-${C}}"})
        self.assertEqual(ctx.exception.keys, ("C",))

    def test_missing_inside_unused_default_is_not_reported(self) -> None:
        self.assertEqual(resolve_env({"A": "${B:-${C}}", "B": "set"}), {"A": "set", "B": "set"})

    def test_missing_is_error_not_empty_string(self) -> None:
        with self.assertRaises(EnvMissingKeyError):
            resolve_env({"A": "${B}"})

    def test_missing_key_error_is_template_error(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A": "${B}"})


class TestMalformedTemplates(unittest.TestCase):
    def test_unterminated_reference(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A": "${B"})

    def test_unterminated_default(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A": "${B:-x"})

    def test_empty_name(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A": "${}"})

    def test_name_starting_with_digit(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A": "${1X}"})

    def test_unsupported_operator(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A": "${B-x}"})

    def test_bad_name_with_space(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A": "${B C}"})

    def test_malformed_layer_value_rejected_even_when_unused(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A": "x"}, [{"UNUSED": "${oops"}])

    def test_malformed_default_rejected_even_when_set(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A": "${B:-${oops}", "B": "set"})

    def test_invalid_name_in_templates(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"bad-name": "x"})

    def test_invalid_name_in_layer(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A": "x"}, [{"": "x"}])

    def test_empty_name_key_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"": "x"})


class TestInputTypeValidation(unittest.TestCase):
    def test_templates_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env(None)  # type: ignore[arg-type]

    def test_templates_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([("A", "x")])  # type: ignore[arg-type]

    def test_non_str_key_rejected_before_hashing(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({1: "x"})  # type: ignore[dict-item]

    def test_tuple_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({("A",): "x"})  # type: ignore[dict-item]

    def test_non_str_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": ["x"]})  # type: ignore[dict-item]

    def test_none_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": None})  # type: ignore[dict-item]

    def test_int_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": 5})  # type: ignore[dict-item]

    def test_bool_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": False})  # type: ignore[dict-item]

    def test_layers_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, "AB")  # type: ignore[arg-type]

    def test_layers_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, b"ab")  # type: ignore[arg-type]

    def test_layers_mapping_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, {"B": "y"})  # type: ignore[arg-type]

    def test_layer_element_not_mapping_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, [["B", "y"]])  # type: ignore[list-item]

    def test_layer_element_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, [None])  # type: ignore[list-item]

    def test_layer_non_str_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, [{2: "y"}])  # type: ignore[dict-item]

    def test_layer_non_str_value_rejected_even_if_unused(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, [{"UNUSED": 1}])  # type: ignore[dict-item]

    def test_layer_list_value_rejected_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, [{"B": ["nested", "list"]}])  # type: ignore[dict-item]

    def test_expand_template_non_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            expand_template(["x"])  # type: ignore[arg-type]

    def test_expand_template_non_mapping_layer_rejected(self) -> None:
        with self.assertRaises(TypeError):
            expand_template("x", [1])  # type: ignore[list-item]


class TestMaxDepth(unittest.TestCase):
    def test_default_depth_constant(self) -> None:
        self.assertEqual(DEFAULT_MAX_DEPTH, 32)
        self.assertEqual(MAX_DEPTH_LIMIT, 200)

    def test_chain_within_depth_resolves(self) -> None:
        templates = {f"V{i}": f"${{V{i + 1}}}" for i in range(4)}
        templates["V4"] = "end"
        self.assertEqual(resolve_env(templates, max_depth=10)["V0"], "end")

    def test_chain_beyond_depth_rejected(self) -> None:
        templates = {f"V{i}": f"${{V{i + 1}}}" for i in range(6)}
        templates["V6"] = "end"
        with self.assertRaises(EnvTemplateError) as ctx:
            resolve_env(templates, max_depth=3)
        self.assertNotIsInstance(ctx.exception, EnvCycleError)

    def test_depth_one_allows_only_literals(self) -> None:
        self.assertEqual(resolve_env({"A": "plain"}, max_depth=1), {"A": "plain"})

    def test_depth_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env({"A": "x"}, max_depth=0)

    def test_depth_above_limit_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env({"A": "x"}, max_depth=MAX_DEPTH_LIMIT + 1)

    def test_depth_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, max_depth=True)

    def test_depth_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, max_depth=2.0)  # type: ignore[arg-type]

    def test_depth_huge_int_rejected_without_overflow(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env({"A": "x"}, max_depth=10**30)

    def test_depth_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, max_depth=None)  # type: ignore[arg-type]


class TestDataclassesAndErrors(unittest.TestCase):
    def test_diagnostic_is_frozen(self) -> None:
        diag = EnvLookupDiagnostic("A", ("B",))
        with self.assertRaises(AttributeError):
            diag.name = "C"  # type: ignore[misc]

    def test_cycle_error_path_is_tuple(self) -> None:
        err = EnvCycleError(("A", "B", "A"))
        self.assertEqual(err.path, ("A", "B", "A"))

    def test_missing_error_keys_property(self) -> None:
        err = EnvMissingKeyError((EnvLookupDiagnostic("X", ("A",)),))
        self.assertEqual(err.keys, ("X",))


if __name__ == "__main__":
    unittest.main()
