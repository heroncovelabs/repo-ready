import unittest

from repo_ready.d30a_env_resolve_006 import (
    MAX_NESTING,
    EnvCycleError,
    EnvLayerError,
    EnvResolution,
    EnvResolveError,
    EnvTemplateError,
    MissingEnvKeyError,
    resolve_env,
)


class TestHappyPath(unittest.TestCase):
    def test_plain_text_without_references(self) -> None:
        self.assertEqual(resolve_env("hello world"), EnvResolution("hello world", ()))

    def test_empty_template_returns_empty_string(self) -> None:
        self.assertEqual(resolve_env(""), EnvResolution("", ()))

    def test_simple_reference(self) -> None:
        result = resolve_env("${HOST}", [{"HOST": "example"}])
        self.assertEqual(result, EnvResolution("example", ("HOST",)))

    def test_reference_with_surrounding_text(self) -> None:
        result = resolve_env("http://${HOST}:${PORT}/", [{"HOST": "h", "PORT": "8080"}])
        self.assertEqual(result.value, "http://h:8080/")

    def test_default_used_when_missing(self) -> None:
        self.assertEqual(resolve_env("${PORT:-8080}").value, "8080")

    def test_default_ignored_when_defined(self) -> None:
        self.assertEqual(resolve_env("${PORT:-8080}", [{"PORT": "9000"}]).value, "9000")

    def test_empty_default_allowed(self) -> None:
        self.assertEqual(resolve_env("a${X:-}b").value, "ab")

    def test_defined_empty_value_wins_over_default(self) -> None:
        self.assertEqual(resolve_env("${X:-fallback}", [{"X": ""}]).value, "")

    def test_default_containing_colon_and_dollar(self) -> None:
        self.assertEqual(resolve_env("${URL:-http://a:1/$x}").value, "http://a:1/$x")

    def test_nested_reference_in_default(self) -> None:
        result = resolve_env("${A:-${B:-deep}}", [{"B": "b"}])
        self.assertEqual(result, EnvResolution("b", ("A", "B")))

    def test_nested_default_fallback_to_inner_default(self) -> None:
        self.assertEqual(resolve_env("${A:-${B:-deep}}").value, "deep")

    def test_first_layer_wins(self) -> None:
        result = resolve_env("${X}", [{"X": "first"}, {"X": "second"}])
        self.assertEqual(result.value, "first")

    def test_later_layer_used_when_earlier_lacks_key(self) -> None:
        self.assertEqual(resolve_env("${X}", [{}, {"X": "second"}]).value, "second")

    def test_layer_value_is_expanded_recursively(self) -> None:
        layers = [{"URL": "${SCHEME}://${HOST}"}, {"SCHEME": "https", "HOST": "h"}]
        result = resolve_env("${URL}", layers)
        self.assertEqual(result, EnvResolution("https://h", ("URL", "SCHEME", "HOST")))

    def test_layer_value_default_applies_inside_layer(self) -> None:
        self.assertEqual(resolve_env("${A}", [{"A": "${B:-x}"}]).value, "x")

    def test_repeated_reference_expanded_once_and_listed_once(self) -> None:
        result = resolve_env("${A}${A}${A}", [{"A": "x"}])
        self.assertEqual(result, EnvResolution("xxx", ("A",)))

    def test_shared_dependency_in_diamond_is_not_a_cycle(self) -> None:
        layers = [{"A": "${B}${C}", "B": "${D}", "C": "${D}", "D": "d"}]
        self.assertEqual(resolve_env("${A}", layers).value, "dd")

    def test_lone_dollar_is_literal(self) -> None:
        self.assertEqual(resolve_env("cost $5 and $ alone $").value, "cost $5 and $ alone $")

    def test_closing_brace_outside_reference_is_literal(self) -> None:
        self.assertEqual(resolve_env("a}b}").value, "a}b}")

    def test_references_order_is_first_encounter(self) -> None:
        result = resolve_env("${Z}${A:-${M}}${Z}", [{"Z": "1", "M": "2"}])
        self.assertEqual(result.references, ("Z", "A", "M"))

    def test_unevaluated_default_references_are_not_listed(self) -> None:
        result = resolve_env("${A:-${B}}", [{"A": "a"}])
        self.assertEqual(result.references, ("A",))

    def test_layers_accepts_tuple(self) -> None:
        self.assertEqual(resolve_env("${X}", ({"X": "t"},)).value, "t")

    def test_result_is_frozen(self) -> None:
        result = resolve_env("x")
        with self.assertRaises(AttributeError):
            result.value = "y"  # type: ignore[misc]

    def test_is_deterministic(self) -> None:
        layers = [{"A": "${B}-${C}"}, {"B": "1", "C": "2"}]
        self.assertEqual(resolve_env("${A}", layers), resolve_env("${A}", layers))


class TestMissingKeys(unittest.TestCase):
    def test_missing_key_without_default_raises(self) -> None:
        with self.assertRaises(MissingEnvKeyError) as ctx:
            resolve_env("${NOPE}", [{"OTHER": "x"}])
        self.assertEqual(ctx.exception.key, "NOPE")
        self.assertEqual(ctx.exception.chain, ())

    def test_missing_key_diagnostic_includes_reference_chain(self) -> None:
        with self.assertRaises(MissingEnvKeyError) as ctx:
            resolve_env("${A}", [{"A": "${B}"}])
        self.assertEqual(ctx.exception.key, "B")
        self.assertEqual(ctx.exception.chain, ("A",))
        self.assertIn("'B'", str(ctx.exception))
        self.assertIn("(referenced via A)", str(ctx.exception))

    def test_missing_key_is_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env("${NOPE}")

    def test_missing_key_inside_default_still_raises(self) -> None:
        with self.assertRaises(MissingEnvKeyError) as ctx:
            resolve_env("${A:-${B}}")
        self.assertEqual(ctx.exception.key, "B")

    def test_missing_key_in_unused_default_branch_is_not_raised(self) -> None:
        self.assertEqual(resolve_env("${A:-${B}}", [{"A": "a"}]).value, "a")


class TestCycles(unittest.TestCase):
    def test_self_reference(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env("${A}", [{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_two_step_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env("${A}", [{"A": "${B}", "B": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_cycle_not_on_entry_path_reports_only_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env("${X}", [{"X": "${B}", "B": "${C}", "C": "${B}"}])
        self.assertEqual(ctx.exception.cycle, ("B", "C", "B"))

    def test_cycle_message_names_the_path(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env("${A}", [{"A": "${B}", "B": "${A}"}])
        self.assertIn("A -> B -> A", str(ctx.exception))

    def test_cycle_is_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env("${A}", [{"A": "${A}"}])


class TestTemplateErrors(unittest.TestCase):
    def test_unterminated_reference(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env("${HOST")

    def test_unterminated_default(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env("${A:-abc")

    def test_empty_name(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env("${}")

    def test_name_starting_with_digit(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env("${1A}")

    def test_name_with_hyphen(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env("${A-B}")

    def test_unsupported_operator(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env("${A:+x}")

    def test_unterminated_nested_default(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env("${A:-${B:-x}")

    def test_malformed_layer_value_reports_template_error(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env("${A}", [{"A": "${oops"}])

    def test_template_nesting_limit(self) -> None:
        template = "${A:-" * (MAX_NESTING + 2) + "x" + "}" * (MAX_NESTING + 2)
        with self.assertRaises(EnvTemplateError):
            resolve_env(template)

    def test_template_nesting_at_limit_is_accepted(self) -> None:
        template = "${A:-" * 5 + "x" + "}" * 5
        self.assertEqual(resolve_env(template).value, "x")

    def test_long_reference_chain_hits_limit_cleanly(self) -> None:
        layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(MAX_NESTING + 5)}]
        layers[0][f"V{MAX_NESTING + 5}"] = "end"
        with self.assertRaises(EnvResolveError):
            resolve_env("${V0}", layers)

    def test_reference_chain_below_limit_resolves(self) -> None:
        n = MAX_NESTING // 2
        layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(n)}]
        layers[0][f"V{n}"] = "end"
        self.assertEqual(resolve_env("${V0}", layers).value, "end")


class TestInputValidation(unittest.TestCase):
    def test_template_none_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env(None)  # type: ignore[arg-type]

    def test_template_bytes_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env(b"${A}")  # type: ignore[arg-type]

    def test_template_int_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env(3)  # type: ignore[arg-type]

    def test_layers_none_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("x", None)  # type: ignore[arg-type]

    def test_layers_string_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("x", "abc")  # type: ignore[arg-type]

    def test_layers_bytes_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("x", b"abc")  # type: ignore[arg-type]

    def test_layers_single_mapping_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("x", {"A": "1"})  # type: ignore[arg-type]

    def test_layer_not_mapping_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("x", [["A", "1"]])  # type: ignore[list-item]

    def test_layer_none_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("x", [None])  # type: ignore[list-item]

    def test_layer_key_not_str_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("x", [{1: "a"}])  # type: ignore[dict-item]

    def test_layer_value_not_str_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("x", [{"A": 1}])  # type: ignore[dict-item]

    def test_layer_value_list_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("x", [{"A": ["a"]}])  # type: ignore[dict-item]

    def test_layer_value_none_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("x", [{"A": None}])  # type: ignore[dict-item]

    def test_unused_layer_record_is_still_validated(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("plain", [{"A": 1}])  # type: ignore[dict-item]

    def test_invalid_layer_key_name_is_layer_error(self) -> None:
        with self.assertRaises(EnvLayerError):
            resolve_env("plain", [{"BAD KEY": "x"}])

    def test_empty_layer_key_is_layer_error(self) -> None:
        with self.assertRaises(EnvLayerError):
            resolve_env("plain", [{"": "x"}])

    def test_layer_key_with_digit_prefix_is_layer_error(self) -> None:
        with self.assertRaises(EnvLayerError):
            resolve_env("plain", [{"1A": "x"}])

    def test_layer_key_trailing_newline_is_layer_error(self) -> None:
        with self.assertRaises(EnvLayerError):
            resolve_env("plain", [{"A\n": "x"}])

    def test_empty_layers_sequence_is_allowed(self) -> None:
        self.assertEqual(resolve_env("${A:-z}", []).value, "z")

    def test_empty_layer_mapping_is_allowed(self) -> None:
        self.assertEqual(resolve_env("${A:-z}", [{}]).value, "z")

    def test_layer_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(EnvLayerError, ValueError))
        self.assertTrue(issubclass(EnvTemplateError, ValueError))


if __name__ == "__main__":
    unittest.main()
