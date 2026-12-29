import dataclasses
import unittest
from collections import OrderedDict

from repo_ready.d29a_env_resolve_036 import (
    MAX_NESTING_DEPTH,
    CyclicEnvReferenceError,
    EnvResolution,
    EnvResolveError,
    MissingEnvKeyError,
    TemplateSyntaxError,
    resolve_env_template,
    resolve_env_templates,
)


def res(template, *layers):
    return resolve_env_template(template, list(layers))


class TestHappyPath(unittest.TestCase):
    def test_plain_literal_is_returned_unchanged(self):
        self.assertEqual(res("hello world").value, "hello world")

    def test_simple_reference(self):
        self.assertEqual(res("${HOST}", {"HOST": "example"}).value, "example")

    def test_default_used_when_unset(self):
        r = res("${PORT:-8080}", {})
        self.assertEqual(r.value, "8080")
        self.assertEqual(r.defaulted, ("PORT",))

    def test_default_not_used_when_set(self):
        r = res("${PORT:-8080}", {"PORT": "9000"})
        self.assertEqual(r.value, "9000")
        self.assertEqual(r.defaulted, ())

    def test_empty_default_is_allowed(self):
        self.assertEqual(res("a${X:-}b", {}).value, "ab")

    def test_multiple_placeholders_in_one_template(self):
        self.assertEqual(res("${A}:${B:-2}", {"A": "1"}).value, "1:2")

    def test_nested_default_expands_inner_placeholder(self):
        self.assertEqual(res("${A:-${B:-deep}}", {}).value, "deep")

    def test_nested_default_inner_value_used(self):
        self.assertEqual(res("${A:-${B:-deep}}", {"B": "set"}).value, "set")

    def test_default_containing_literal_text(self):
        self.assertEqual(res("${A:-x/y:z}", {}).value, "x/y:z")

    def test_bare_dollar_is_literal(self):
        self.assertEqual(res("$HOME and $ and $1", {}).value, "$HOME and $ and $1")

    def test_brace_outside_placeholder_is_literal(self):
        self.assertEqual(res("a } b {c}", {}).value, "a } b {c}")

    def test_first_layer_wins(self):
        self.assertEqual(res("${K}", {"K": "one"}, {"K": "two"}).value, "one")

    def test_later_layer_used_when_earlier_lacks_key(self):
        self.assertEqual(res("${K}", {"J": "x"}, {"K": "two"}).value, "two")

    def test_empty_value_in_earlier_layer_falls_through(self):
        self.assertEqual(res("${K}", {"K": ""}, {"K": "two"}).value, "two")

    def test_empty_value_counts_as_unset_for_default(self):
        self.assertEqual(res("${K:-dflt}", {"K": ""}).value, "dflt")

    def test_empty_template_gives_empty_value(self):
        r = res("")
        self.assertEqual(r.value, "")
        self.assertEqual(r.references, ())

    def test_no_layers_with_literal_only(self):
        self.assertEqual(resolve_env_template("plain", ()).value, "plain")

    def test_layer_value_is_expanded_as_template(self):
        self.assertEqual(res("${URL}", {"URL": "http://${HOST:-h}/x", "HOST": "srv"}).value, "http://srv/x")

    def test_layer_value_default_chain(self):
        r = res("${A}", {"A": "${B:-${C:-end}}"})
        self.assertEqual(r.value, "end")
        self.assertEqual(r.defaulted, ("B", "C"))

    def test_value_containing_bare_dollar_is_literal(self):
        self.assertEqual(res("${A}", {"A": "$5"}).value, "$5")

    def test_result_is_frozen_dataclass(self):
        r = res("${A:-x}", {})
        self.assertIsInstance(r, EnvResolution)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.value = "other"

    def test_references_sorted_and_unique(self):
        r = res("${Z}${A}${Z:-q}${M:-1}", {"Z": "1", "A": "2"})
        self.assertEqual(r.references, ("A", "M", "Z"))

    def test_references_include_names_seen_through_values(self):
        r = res("${A}", {"A": "${B}"}, {"B": "b"})
        self.assertEqual(r.references, ("A", "B"))

    def test_defaulted_sorted(self):
        r = res("${Z:-1}${A:-2}", {})
        self.assertEqual(r.defaulted, ("A", "Z"))

    def test_deterministic_repeated_calls(self):
        layers = [{"A": "${B:-x}", "C": "c"}]
        self.assertEqual(res("${A}${C}", *layers), res("${A}${C}", *layers))

    def test_name_with_digits_and_underscores(self):
        self.assertEqual(res("${_A_1:-z}", {}).value, "z")

    def test_layer_mapping_not_mutated(self):
        layer = {"A": "1"}
        res("${A}", layer)
        self.assertEqual(layer, {"A": "1"})

    def test_ordered_dict_layer_accepted(self):
        self.assertEqual(res("${A}", OrderedDict([("A", "v")])).value, "v")


class TestResolveTemplates(unittest.TestCase):
    def test_results_sorted_by_name(self):
        out = resolve_env_templates({"B": "2", "A": "1"})
        self.assertEqual([name for name, _ in out], ["A", "B"])
        self.assertEqual(out[0][1].value, "1")

    def test_templates_reference_each_other(self):
        out = dict(resolve_env_templates({"BASE": "/srv", "DIR": "${BASE}/data"}))
        self.assertEqual(out["DIR"].value, "/srv/data")

    def test_templates_fall_back_to_layers(self):
        out = dict(resolve_env_templates({"A": "${X}"}, [{"X": "from-layer"}]))
        self.assertEqual(out["A"].value, "from-layer")

    def test_templates_take_precedence_over_layers(self):
        out = dict(resolve_env_templates({"A": "${X}", "X": "own"}, [{"X": "layer"}]))
        self.assertEqual(out["A"].value, "own")

    def test_empty_templates_mapping(self):
        self.assertEqual(resolve_env_templates({}), ())

    def test_self_reference_is_cycle(self):
        with self.assertRaises(CyclicEnvReferenceError) as cm:
            resolve_env_templates({"A": "${A}"})
        self.assertEqual(cm.exception.cycle, ("A", "A"))

    def test_mutual_reference_is_cycle(self):
        with self.assertRaises(CyclicEnvReferenceError):
            resolve_env_templates({"A": "${B}", "B": "${A}"})

    def test_missing_key_in_template_raises(self):
        with self.assertRaises(MissingEnvKeyError):
            resolve_env_templates({"A": "${NOPE}"})

    def test_templates_not_mapping_raises_type_error(self):
        with self.assertRaises(TypeError):
            resolve_env_templates([("A", "1")])

    def test_template_value_not_str_raises_type_error(self):
        with self.assertRaises(TypeError):
            resolve_env_templates({"A": 1})

    def test_template_key_not_str_raises_type_error(self):
        with self.assertRaises(TypeError):
            resolve_env_templates({1: "x"})

    def test_template_key_invalid_name_raises_value_error(self):
        with self.assertRaises(ValueError):
            resolve_env_templates({"BAD-KEY": "x"})

    def test_layers_wrong_type_raises(self):
        with self.assertRaises(TypeError):
            resolve_env_templates({"A": "x"}, {"K": "v"})

    def test_layers_default_is_empty(self):
        self.assertEqual(dict(resolve_env_templates({"A": "${B:-1}"}))["A"].value, "1")

    def test_invalid_layer_inside_templates_call_raises(self):
        with self.assertRaises(TypeError):
            resolve_env_templates({"A": "x"}, [{"K": 1}])


class TestCycles(unittest.TestCase):
    def test_direct_cycle_through_layer(self):
        with self.assertRaises(CyclicEnvReferenceError) as cm:
            res("${A}", {"A": "${A}"})
        self.assertEqual(cm.exception.cycle, ("A", "A"))

    def test_indirect_cycle_reports_path(self):
        with self.assertRaises(CyclicEnvReferenceError) as cm:
            res("${A}", {"A": "${B}", "B": "${C}", "C": "${B}"})
        self.assertEqual(cm.exception.cycle, ("B", "C", "B"))

    def test_cycle_error_is_env_resolve_error(self):
        with self.assertRaises(EnvResolveError):
            res("${A}", {"A": "${A}"})

    def test_self_default_is_cycle_when_value_present(self):
        with self.assertRaises(CyclicEnvReferenceError):
            res("${A}", {"A": "${A:-x}"})

    def test_default_referring_to_own_name_is_missing_not_cycle(self):
        with self.assertRaises(MissingEnvKeyError) as cm:
            res("${A:-${A}}", {})
        self.assertEqual(cm.exception.name, "A")

    def test_repeated_non_cyclic_reference_is_fine(self):
        self.assertEqual(res("${A}${A}", {"A": "x"}).value, "xx")

    def test_diamond_is_not_cycle(self):
        self.assertEqual(res("${A}", {"A": "${B}${C}", "B": "${D}", "C": "${D}", "D": "d"}).value, "dd")


class TestMissingKeys(unittest.TestCase):
    def test_missing_without_default_raises(self):
        with self.assertRaises(MissingEnvKeyError) as cm:
            res("${NOPE}", {})
        self.assertEqual(cm.exception.name, "NOPE")
        self.assertEqual(cm.exception.chain, ())

    def test_missing_reports_chain(self):
        with self.assertRaises(MissingEnvKeyError) as cm:
            res("${A}", {"A": "${B}"})
        self.assertEqual(cm.exception.name, "B")
        self.assertEqual(cm.exception.chain, ("A",))
        self.assertIn("referenced via A", str(cm.exception))

    def test_missing_inside_default_raises(self):
        with self.assertRaises(MissingEnvKeyError) as cm:
            res("${A:-${B}}", {})
        self.assertEqual(cm.exception.name, "B")

    def test_unused_default_with_missing_key_is_not_evaluated(self):
        self.assertEqual(res("${A:-${B}}", {"A": "ok"}).value, "ok")

    def test_empty_value_without_default_is_missing(self):
        with self.assertRaises(MissingEnvKeyError):
            res("${A}", {"A": ""})

    def test_missing_error_is_value_error(self):
        with self.assertRaises(ValueError):
            res("${A}", {})

    def test_missing_message_names_key(self):
        with self.assertRaises(MissingEnvKeyError) as cm:
            res("${DB_URL}", {})
        self.assertIn("'DB_URL'", str(cm.exception))


class TestSyntaxErrors(unittest.TestCase):
    def test_unterminated_placeholder(self):
        with self.assertRaises(TemplateSyntaxError):
            res("${A", {})

    def test_unterminated_placeholder_after_name_end(self):
        with self.assertRaises(TemplateSyntaxError):
            res("x${A}${B", {"A": "1"})

    def test_unterminated_default(self):
        with self.assertRaises(TemplateSyntaxError):
            res("${A:-x", {})

    def test_unterminated_nested_default(self):
        with self.assertRaises(TemplateSyntaxError):
            res("${A:-${B:-x}", {})

    def test_empty_placeholder(self):
        with self.assertRaises(TemplateSyntaxError):
            res("${}", {})

    def test_name_starting_with_digit(self):
        with self.assertRaises(TemplateSyntaxError):
            res("${1A}", {})

    def test_name_with_dash(self):
        with self.assertRaises(TemplateSyntaxError):
            res("${A-B}", {})

    def test_bad_operator(self):
        with self.assertRaises(TemplateSyntaxError):
            res("${A:+x}", {})

    def test_bad_operator_after_name(self):
        with self.assertRaises(TemplateSyntaxError):
            res("${A x}", {})

    def test_syntax_error_is_env_resolve_error(self):
        with self.assertRaises(EnvResolveError):
            res("${", {})

    def test_malformed_layer_value_reports_variable(self):
        with self.assertRaises(TemplateSyntaxError) as cm:
            res("${A}", {"A": "${oops"})
        self.assertIn("'A'", str(cm.exception))

    def test_nesting_limit_enforced(self):
        deep = "${A:-" * (MAX_NESTING_DEPTH + 1) + "x" + "}" * (MAX_NESTING_DEPTH + 1)
        with self.assertRaises(TemplateSyntaxError):
            res(deep, {})

    def test_nesting_at_limit_allowed(self):
        deep = "${A:-" * MAX_NESTING_DEPTH + "x" + "}" * MAX_NESTING_DEPTH
        self.assertEqual(res(deep, {}).value, "x")

    def test_reference_chain_limit_enforced(self):
        layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(MAX_NESTING_DEPTH + 5)}
        layer[f"V{MAX_NESTING_DEPTH + 5}"] = "end"
        with self.assertRaises(EnvResolveError) as cm:
            res("${V0}", layer)
        self.assertNotIsInstance(cm.exception, MissingEnvKeyError)


class TestInvalidInputs(unittest.TestCase):
    def test_template_none_raises_type_error(self):
        with self.assertRaises(TypeError):
            resolve_env_template(None, [])

    def test_template_bytes_raises_type_error(self):
        with self.assertRaises(TypeError):
            resolve_env_template(b"${A}", [])

    def test_template_list_raises_type_error(self):
        with self.assertRaises(TypeError):
            resolve_env_template(["${A}"], [])

    def test_layers_none_raises_type_error(self):
        with self.assertRaises(TypeError):
            resolve_env_template("x", None)

    def test_layers_dict_raises_type_error(self):
        with self.assertRaises(TypeError):
            resolve_env_template("x", {"A": "1"})

    def test_layers_string_raises_type_error(self):
        with self.assertRaises(TypeError):
            resolve_env_template("x", "A=1")

    def test_layer_not_mapping_raises_type_error(self):
        with self.assertRaises(TypeError):
            resolve_env_template("x", [["A", "1"]])

    def test_layer_none_raises_type_error(self):
        with self.assertRaises(TypeError):
            resolve_env_template("x", [None])

    def test_layer_key_not_str_raises_type_error(self):
        with self.assertRaises(TypeError):
            resolve_env_template("x", [{1: "1"}])

    def test_layer_value_not_str_raises_type_error(self):
        with self.assertRaises(TypeError):
            resolve_env_template("x", [{"A": 1}])

    def test_layer_value_list_raises_type_error(self):
        with self.assertRaises(TypeError):
            resolve_env_template("x", [{"A": ["1"]}])

    def test_layer_value_none_raises_type_error(self):
        with self.assertRaises(TypeError):
            resolve_env_template("x", [{"A": None}])

    def test_layer_value_bool_raises_type_error(self):
        with self.assertRaises(TypeError):
            resolve_env_template("x", [{"A": False}])

    def test_bad_layer_entry_after_valid_one_raises(self):
        with self.assertRaises(TypeError):
            resolve_env_template("${A}", [{"A": "1"}, {"B": 2}])

    def test_layer_key_invalid_name_raises_value_error(self):
        with self.assertRaises(ValueError):
            resolve_env_template("x", [{"BAD KEY": "1"}])

    def test_layer_key_empty_raises_value_error(self):
        with self.assertRaises(ValueError):
            resolve_env_template("x", [{"": "1"}])

    def test_layer_key_with_leading_digit_raises_value_error(self):
        with self.assertRaises(ValueError):
            resolve_env_template("x", [{"1A": "1"}])

    def test_layer_key_with_newline_raises_value_error(self):
        with self.assertRaises(ValueError):
            resolve_env_template("x", [{"A\n": "1"}])

    def test_huge_integer_value_is_type_error_not_overflow(self):
        with self.assertRaises(TypeError):
            resolve_env_template("x", [{"A": 10 ** 400}])

    def test_template_error_is_value_error(self):
        with self.assertRaises(ValueError):
            resolve_env_template("${", [])


if __name__ == "__main__":
    unittest.main()
