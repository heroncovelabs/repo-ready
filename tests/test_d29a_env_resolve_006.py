import unittest

from repo_ready.d29a_env_resolve_006 import (
    MAX_NESTING,
    EnvCycleError,
    EnvMissingKeyError,
    EnvResolveError,
    EnvTemplateError,
    resolve_env,
    resolve_template,
)


class TestHappyPaths(unittest.TestCase):
    def test_plain_literal_passes_through(self) -> None:
        self.assertEqual(resolve_env({"A": "hello world"}), {"A": "hello world"})

    def test_reference_to_base_environment(self) -> None:
        self.assertEqual(resolve_env({"A": "${HOME}/x"}, {"HOME": "/h"}), {"A": "/h/x"})

    def test_default_used_when_base_missing(self) -> None:
        self.assertEqual(resolve_env({"A": "${PORT:-8080}"}), {"A": "8080"})

    def test_default_ignored_when_base_set(self) -> None:
        self.assertEqual(resolve_env({"A": "${PORT:-8080}"}, {"PORT": "9"}), {"A": "9"})

    def test_default_used_when_base_empty(self) -> None:
        self.assertEqual(resolve_env({"A": "${PORT:-8080}"}, {"PORT": ""}), {"A": "8080"})

    def test_empty_base_value_kept_without_default(self) -> None:
        self.assertEqual(resolve_env({"A": "[${X}]"}, {"X": ""}), {"A": "[]"})

    def test_layered_template_reference(self) -> None:
        result = resolve_env({"URL": "http://${HOST}:${PORT}", "HOST": "${NAME:-local}"}, {"PORT": "1"})
        self.assertEqual(result, {"HOST": "local", "URL": "http://local:1"})

    def test_template_layer_overrides_base(self) -> None:
        self.assertEqual(resolve_env({"A": "x", "B": "${A}"}, {"A": "base"}), {"A": "x", "B": "x"})

    def test_nested_default(self) -> None:
        self.assertEqual(resolve_env({"A": "${X:-${Y:-z}}"}), {"A": "z"})

    def test_default_containing_literal_text(self) -> None:
        self.assertEqual(resolve_env({"A": "${X:-a b:c}"}), {"A": "a b:c"})

    def test_default_is_lazy(self) -> None:
        # The default references a missing key, but it is never needed.
        self.assertEqual(resolve_env({"A": "${X:-${MISSING}}"}, {"X": "ok"}), {"A": "ok"})

    def test_lone_dollar_is_literal(self) -> None:
        self.assertEqual(resolve_env({"A": "$5 and $$ and $ {x}"}), {"A": "$5 and $$ and $ {x}"})

    def test_resolve_template_standalone(self) -> None:
        self.assertEqual(resolve_template("${A}-${B:-b}", {"A": "a"}), "a-b")

    def test_resolve_template_without_environment(self) -> None:
        self.assertEqual(resolve_template("plain"), "plain")


class TestEmptyAndBoundary(unittest.TestCase):
    def test_empty_templates_gives_empty_dict(self) -> None:
        self.assertEqual(resolve_env({}), {})

    def test_base_none_equals_empty(self) -> None:
        self.assertEqual(resolve_env({"A": "a"}, None), resolve_env({"A": "a"}, {}))

    def test_empty_template_string(self) -> None:
        self.assertEqual(resolve_env({"A": ""}), {"A": ""})

    def test_empty_template_text_standalone(self) -> None:
        self.assertEqual(resolve_template(""), "")

    def test_single_character_name(self) -> None:
        self.assertEqual(resolve_env({"_": "${a:-x}"}), {"_": "x"})

    def test_nesting_at_limit_is_allowed(self) -> None:
        text = "${X:-" * MAX_NESTING + "end" + "}" * MAX_NESTING
        self.assertEqual(resolve_template(text), "end")

    def test_nesting_over_limit_rejected(self) -> None:
        text = "${X:-" * (MAX_NESTING + 1) + "end" + "}" * (MAX_NESTING + 1)
        with self.assertRaises(EnvTemplateError):
            resolve_template(text)

    def test_chain_depth_limit(self) -> None:
        templates = {f"K{i:03d}": f"${{K{i + 1:03d}}}" for i in range(MAX_NESTING + 5)}
        templates[f"K{MAX_NESTING + 5:03d}"] = "end"
        with self.assertRaises(EnvTemplateError):
            resolve_env(templates)

    def test_chain_within_depth_limit(self) -> None:
        templates = {f"K{i:03d}": f"${{K{i + 1:03d}}}" for i in range(10)}
        templates["K010"] = "end"
        self.assertEqual(resolve_env(templates)["K000"], "end")


class TestCycles(unittest.TestCase):
    def test_self_reference_is_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"A": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_two_key_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"A": "${B}", "B": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_cycle_path_starts_at_cycle_entry(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"A": "${B}", "B": "${C}", "C": "${B:-x}"})
        self.assertEqual(ctx.exception.cycle, ("B", "C", "B"))

    def test_cycle_through_default_is_detected(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env({"A": "${B:-x}", "B": "${A:-y}"})

    def test_cycle_message_names_path(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"A": "${B}", "B": "${A}"})
        self.assertEqual(str(ctx.exception), "template cycle: A -> B -> A")

    def test_shared_dependency_is_not_a_cycle(self) -> None:
        result = resolve_env({"A": "${C}${C}", "B": "${C}", "C": "c"})
        self.assertEqual(result, {"A": "cc", "B": "c", "C": "c"})


class TestMissingKeys(unittest.TestCase):
    def test_missing_key_raises(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env({"A": "${NOPE}"})
        self.assertEqual(ctx.exception.name, "NOPE")
        self.assertEqual(ctx.exception.referenced_by, ("A",))

    def test_missing_key_chain_recorded(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env({"A": "${B}", "B": "${C}", "C": "${NOPE}"})
        self.assertEqual(ctx.exception.referenced_by, ("A", "B", "C"))
        self.assertIn("A -> B -> C", str(ctx.exception))

    def test_missing_key_in_standalone_template(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_template("${NOPE}")
        self.assertEqual(ctx.exception.referenced_by, ())
        self.assertIn("<top level>", str(ctx.exception))

    def test_missing_key_reported_in_sorted_order(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env({"Z": "${Z1}", "A": "${A1}"})
        self.assertEqual(ctx.exception.name, "A1")


class TestMalformedTemplates(unittest.TestCase):
    def test_unterminated_reference(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A": "${HOME"})

    def test_unterminated_default(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A": "${X:-abc"})

    def test_empty_reference_name(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A": "${}"})

    def test_name_starting_with_digit(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A": "${1X}"})

    def test_unsupported_operator(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A": "${X:?need}"})

    def test_unsupported_dash_without_colon(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A": "${X-d}"})

    def test_standalone_malformed(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_template("${X")

    def test_malformed_error_is_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_template("${")

    def test_stray_closing_brace_is_literal(self) -> None:
        self.assertEqual(resolve_template("a}b"), "a}b")


class TestInvalidInputs(unittest.TestCase):
    def test_templates_not_mapping(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([("A", "a")])  # type: ignore[arg-type]

    def test_templates_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env(None)  # type: ignore[arg-type]

    def test_templates_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("A=a")  # type: ignore[arg-type]

    def test_base_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "a"}, [])  # type: ignore[arg-type]

    def test_base_empty_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "a"}, "")  # type: ignore[arg-type]

    def test_base_zero_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "a"}, 0)  # type: ignore[arg-type]

    def test_template_key_not_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({1: "a"})  # type: ignore[dict-item]

    def test_template_key_tuple_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({("A",): "a"})  # type: ignore[dict-item]

    def test_template_value_not_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": ["a"]})  # type: ignore[dict-item]

    def test_template_value_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": None})  # type: ignore[dict-item]

    def test_template_value_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": True})  # type: ignore[dict-item]

    def test_template_value_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": b"a"})  # type: ignore[dict-item]

    def test_base_key_not_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "a"}, {2: "x"})  # type: ignore[dict-item]

    def test_base_value_not_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "a"}, {"X": 1})  # type: ignore[dict-item]

    def test_base_value_not_str_even_if_unused(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "a"}, {"UNUSED": None})  # type: ignore[dict-item]

    def test_unused_template_value_not_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "a", "B": 3})  # type: ignore[dict-item]

    def test_invalid_template_key_name(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"BAD-NAME": "a"})

    def test_empty_template_key_name(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"": "a"})

    def test_invalid_base_key_name_even_if_unused(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A": "a"}, {"a.b": "x"})

    def test_resolve_template_text_not_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template(b"x")  # type: ignore[arg-type]

    def test_resolve_template_text_none(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template(None)  # type: ignore[arg-type]

    def test_resolve_template_environ_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("a", ["X"])  # type: ignore[arg-type]

    def test_resolve_template_environ_invalid_value(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("a", {"X": 1})  # type: ignore[dict-item]

    def test_all_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(EnvResolveError, ValueError))
        self.assertTrue(issubclass(EnvCycleError, EnvResolveError))
        self.assertTrue(issubclass(EnvMissingKeyError, EnvResolveError))
        self.assertTrue(issubclass(EnvTemplateError, EnvResolveError))


class TestDeterminism(unittest.TestCase):
    def test_output_keys_sorted(self) -> None:
        result = resolve_env({"Z": "1", "A": "2", "M": "3"})
        self.assertEqual(list(result), ["A", "M", "Z"])

    def test_insertion_order_does_not_change_result(self) -> None:
        first = resolve_env({"A": "${B}", "B": "b", "C": "c"})
        second = resolve_env({"C": "c", "B": "b", "A": "${B}"})
        self.assertEqual(first, second)
        self.assertEqual(list(first), list(second))

    def test_repeated_calls_identical(self) -> None:
        templates = {"A": "${B:-x}", "B": "${C}", "C": "c"}
        self.assertEqual(resolve_env(templates), resolve_env(templates))

    def test_input_mapping_not_mutated(self) -> None:
        templates = {"A": "${B:-x}", "B": "b"}
        base = {"Q": "q"}
        resolve_env(templates, base)
        self.assertEqual(templates, {"A": "${B:-x}", "B": "b"})
        self.assertEqual(base, {"Q": "q"})


if __name__ == "__main__":
    unittest.main()
