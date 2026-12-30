import unittest
from collections import OrderedDict

from repo_ready.d30b_env_resolve_016 import (
    MAX_NESTING_DEPTH,
    MAX_REFERENCE_DEPTH,
    EnvCycleError,
    EnvMissingVariableError,
    EnvResolveError,
    EnvTemplateError,
    ResolvedEnv,
    resolve_env,
    resolve_value,
)


class TestResolveValueHappyPath(unittest.TestCase):
    def test_plain_text_is_unchanged(self) -> None:
        self.assertEqual(resolve_value("hello world"), "hello world")

    def test_empty_text_resolves_to_empty(self) -> None:
        self.assertEqual(resolve_value(""), "")

    def test_reference_uses_layer_value(self) -> None:
        self.assertEqual(resolve_value("${HOST}", layers=[{"HOST": "db"}]), "db")

    def test_reference_uses_default_when_undefined(self) -> None:
        self.assertEqual(resolve_value("${PORT:-5432}"), "5432")

    def test_default_is_ignored_when_defined(self) -> None:
        self.assertEqual(resolve_value("${PORT:-5432}", layers=[{"PORT": "6543"}]), "6543")

    def test_empty_default_is_valid(self) -> None:
        self.assertEqual(resolve_value("a${EMPTY:-}b"), "ab")

    def test_empty_layer_value_counts_as_defined(self) -> None:
        self.assertEqual(resolve_value("${X:-fallback}", layers=[{"X": ""}]), "")

    def test_text_around_references_is_kept(self) -> None:
        self.assertEqual(resolve_value("http://${HOST:-localhost}:${PORT:-80}/x"), "http://localhost:80/x")

    def test_lone_dollar_and_brace_are_literal(self) -> None:
        self.assertEqual(resolve_value("cost $5 } ok $"), "cost $5 } ok $")

    def test_default_may_contain_reference(self) -> None:
        self.assertEqual(resolve_value("${A:-${B:-deep}}"), "deep")
        self.assertEqual(resolve_value("${A:-${B:-deep}}", layers=[{"B": "shallow"}]), "shallow")

    def test_default_may_contain_literal_text_and_colons(self) -> None:
        self.assertEqual(resolve_value("${URL:-https://x.test:8080/a}"), "https://x.test:8080/a")

    def test_layer_value_is_not_expanded_again(self) -> None:
        self.assertEqual(resolve_value("${A}", layers=[{"A": "${B}"}]), "${B}")

    def test_templates_are_expanded_recursively(self) -> None:
        templates = {"BASE": "http://${HOST:-localhost}", "URL": "${BASE}/api"}
        self.assertEqual(resolve_value("${URL}", templates=templates), "http://localhost/api")

    def test_layer_overrides_template(self) -> None:
        templates = {"URL": "${BASE}/api", "BASE": "x"}
        self.assertEqual(resolve_value("${URL}", templates, [{"URL": "y"}]), "y")

    def test_later_layer_wins(self) -> None:
        layers = [{"A": "low"}, {"A": "high"}]
        self.assertEqual(resolve_value("${A}", layers=layers), "high")

    def test_later_layer_wins_over_earlier_when_earlier_has_key_only(self) -> None:
        layers = [{"A": "low", "B": "b"}, {"A": "high"}]
        self.assertEqual(resolve_value("${A}-${B}", layers=layers), "high-b")

    def test_none_means_not_given(self) -> None:
        self.assertEqual(resolve_value("${A:-x}", None, None), "x")

    def test_accepts_any_mapping_and_sequence(self) -> None:
        templates = OrderedDict([("A", "${B:-1}")])
        self.assertEqual(resolve_value("${A}", templates, (OrderedDict([("B", "2")]),)), "2")

    def test_repeated_reference_is_resolved_consistently(self) -> None:
        templates = {"A": "${B:-z}"}
        self.assertEqual(resolve_value("${A}${A}", templates), "zz")


class TestResolveValueErrors(unittest.TestCase):
    def test_text_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_value(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            resolve_value(b"${A}")  # type: ignore[arg-type]

    def test_templates_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            resolve_value("x", templates=[("A", "1")])  # type: ignore[arg-type]

    def test_templates_keys_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_value("x", templates={1: "a"})  # type: ignore[dict-item]

    def test_templates_values_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_value("x", templates={"A": ["a"]})  # type: ignore[dict-item]

    def test_layers_must_not_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_value("x", layers="AB")  # type: ignore[arg-type]

    def test_layers_must_be_sequence_not_mapping(self) -> None:
        with self.assertRaises(TypeError):
            resolve_value("x", layers={"A": "1"})  # type: ignore[arg-type]

    def test_layer_elements_must_be_mappings(self) -> None:
        with self.assertRaises(TypeError):
            resolve_value("x", layers=[["A", "1"]])  # type: ignore[list-item]

    def test_layer_values_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_value("x", layers=[{"A": 1}])  # type: ignore[dict-item]

    def test_empty_list_of_layers_is_allowed(self) -> None:
        self.assertEqual(resolve_value("${A:-ok}", layers=[]), "ok")

    def test_empty_name_is_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_value("${}")

    def test_name_starting_with_digit_is_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_value("${1A}")

    def test_name_with_dash_is_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_value("${A-B}")

    def test_unknown_operator_is_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_value("${A-x}")

    def test_unterminated_reference_is_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_value("${A")

    def test_unterminated_default_is_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_value("${A:-b")

    def test_name_with_trailing_newline_is_rejected_in_templates_keys(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_value("x", templates={"A\n": "1"})

    def test_name_with_trailing_newline_is_rejected_in_layer_keys(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_value("x", layers=[{"A\n": "1"}])

    def test_excessive_default_nesting_is_rejected(self) -> None:
        text = "${A:-" * (MAX_NESTING_DEPTH + 1) + "x" + "}" * (MAX_NESTING_DEPTH + 1)
        with self.assertRaises(EnvTemplateError):
            resolve_value(text)

    def test_default_nesting_at_limit_is_allowed(self) -> None:
        text = "${A:-" * MAX_NESTING_DEPTH + "x" + "}" * MAX_NESTING_DEPTH
        self.assertEqual(resolve_value(text), "x")


class TestMissingVariable(unittest.TestCase):
    def test_missing_bare_reference_raises_with_name(self) -> None:
        with self.assertRaises(EnvMissingVariableError) as ctx:
            resolve_value("${DATABASE_URL}")
        self.assertEqual(ctx.exception.name, "DATABASE_URL")
        self.assertEqual(ctx.exception.chain, ())
        self.assertIn("DATABASE_URL", str(ctx.exception))

    def test_missing_reference_reports_template_chain(self) -> None:
        templates = {"URL": "${BASE}/api", "BASE": "${HOST}"}
        with self.assertRaises(EnvMissingVariableError) as ctx:
            resolve_value("${URL}", templates=templates)
        self.assertEqual(ctx.exception.name, "HOST")
        self.assertEqual(ctx.exception.chain, ("URL", "BASE"))
        self.assertIn("URL -> BASE", str(ctx.exception))

    def test_missing_reference_inside_default_is_still_an_error(self) -> None:
        with self.assertRaises(EnvMissingVariableError) as ctx:
            resolve_value("${A:-${B}}")
        self.assertEqual(ctx.exception.name, "B")

    def test_missing_error_is_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_value("${NOPE}")


class TestCycles(unittest.TestCase):
    def test_self_reference_is_a_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"A": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_two_key_cycle_reports_path(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"A": "${B}", "B": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))
        self.assertIn("A -> B -> A", str(ctx.exception))

    def test_cycle_not_on_start_key_path_is_trimmed(self) -> None:
        templates = {"X": "${B}", "B": "${C}", "C": "${B}"}
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_value("${X}", templates=templates)
        self.assertEqual(ctx.exception.cycle, ("B", "C", "B"))

    def test_cycle_through_default_is_detected(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env({"A": "${B:-${A}}", "B": "${A}"})

    def test_layer_breaks_cycle(self) -> None:
        templates = {"A": "${B}", "B": "${A}"}
        self.assertEqual(resolve_value("${A}", templates, [{"A": "set"}]), "set")
        self.assertEqual(resolve_env(templates, [{"A": "set"}]).as_dict(), {"A": "set", "B": "set"})

    def test_cycle_error_is_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env({"A": "${A}"})

    def test_reference_chain_longer_than_limit_is_rejected(self) -> None:
        templates = {f"K{i}": f"${{K{i + 1}}}" for i in range(MAX_REFERENCE_DEPTH + 5)}
        templates[f"K{MAX_REFERENCE_DEPTH + 5}"] = "end"
        with self.assertRaises(EnvTemplateError):
            resolve_env(templates)

    def test_reference_chain_at_limit_resolves(self) -> None:
        count = MAX_REFERENCE_DEPTH - 1
        templates = {f"K{i}": f"${{K{i + 1}}}" for i in range(count)}
        templates[f"K{count}"] = "end"
        self.assertEqual(resolve_env(templates).as_dict()["K0"], "end")


class TestResolveEnv(unittest.TestCase):
    def test_empty_templates_gives_empty_result(self) -> None:
        self.assertEqual(resolve_env({}), ResolvedEnv(()))

    def test_none_templates_gives_empty_result(self) -> None:
        self.assertEqual(resolve_env(None).values, ())

    def test_empty_layers_are_allowed(self) -> None:
        self.assertEqual(resolve_env({"A": "1"}, []).as_dict(), {"A": "1"})

    def test_output_is_sorted_by_name(self) -> None:
        result = resolve_env({"ZED": "z", "ALPHA": "a", "MID": "m"})
        self.assertEqual(result.values, (("ALPHA", "a"), ("MID", "m"), ("ZED", "z")))

    def test_output_is_independent_of_insertion_order(self) -> None:
        forward = resolve_env({"A": "${B:-1}", "B": "2"})
        backward = resolve_env({"B": "2", "A": "${B:-1}"})
        self.assertEqual(forward, backward)

    def test_output_only_contains_template_keys(self) -> None:
        result = resolve_env({"A": "1"}, [{"A": "2", "EXTRA": "3"}])
        self.assertEqual(result.as_dict(), {"A": "2"})

    def test_layers_precedence_matches_resolve_value(self) -> None:
        templates = {"A": "${B:-b}", "B": "${C:-c}"}
        layers = [{"C": "low"}, {"C": "high"}]
        result = resolve_env(templates, layers).as_dict()
        self.assertEqual(result["A"], resolve_value("${A}", templates, layers))

    def test_as_dict_returns_new_dict(self) -> None:
        result = resolve_env({"A": "1"})
        result.as_dict()["A"] = "changed"
        self.assertEqual(result.as_dict(), {"A": "1"})

    def test_missing_reference_in_template_raises(self) -> None:
        with self.assertRaises(EnvMissingVariableError) as ctx:
            resolve_env({"A": "${NOT_SET}"})
        self.assertEqual(ctx.exception.chain, ("A",))

    def test_first_malformed_template_in_sorted_order_is_reported(self) -> None:
        with self.assertRaises(EnvTemplateError) as ctx:
            resolve_env({"Z": "${", "A": "${bad-name}"})
        self.assertIn("'A'", str(ctx.exception))

    def test_malformed_template_error_names_the_key(self) -> None:
        with self.assertRaises(EnvTemplateError) as ctx:
            resolve_env({"DB": "${HOST"})
        self.assertIn("'DB'", str(ctx.exception))

    def test_malformed_template_is_reported_even_when_layer_overrides_it(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A": "${"}, [{"A": "x"}])

    def test_empty_key_is_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"": "x"})

    def test_key_with_space_is_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A B": "x"})

    def test_key_with_trailing_newline_is_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A\n": "x"})

    def test_non_mapping_templates_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([("A", "1")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            resolve_env("A=1")  # type: ignore[arg-type]

    def test_non_str_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": 1})  # type: ignore[dict-item]

    def test_non_str_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({1: "x"})  # type: ignore[dict-item]

    def test_layers_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "1"}, {"A": "1"})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            resolve_env({"A": "1"}, "A")  # type: ignore[arg-type]

    def test_layer_element_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "1"}, [None])  # type: ignore[list-item]

    def test_layer_value_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "1"}, [{"A": None}])  # type: ignore[dict-item]

    def test_layer_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "1"}, [{b"A": "x"}])  # type: ignore[dict-item]

    def test_bool_is_not_accepted_as_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": True})  # type: ignore[dict-item]

    def test_list_value_is_not_hashed_or_compared(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": ["a", ["b"]]})  # type: ignore[dict-item]


class TestResolvedEnv(unittest.TestCase):
    def test_default_is_empty(self) -> None:
        self.assertEqual(ResolvedEnv().values, ())

    def test_values_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            ResolvedEnv([("A", "1")])  # type: ignore[arg-type]

    def test_items_must_be_pairs(self) -> None:
        with self.assertRaises(TypeError):
            ResolvedEnv((("A",),))
        with self.assertRaises(TypeError):
            ResolvedEnv(("A",))  # type: ignore[arg-type]

    def test_pair_members_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            ResolvedEnv(((1, "x"),))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ResolvedEnv((("A", ["x"]),))  # type: ignore[arg-type]

    def test_names_must_be_valid(self) -> None:
        with self.assertRaises(EnvTemplateError):
            ResolvedEnv((("1A", "x"),))

    def test_order_and_uniqueness_are_enforced(self) -> None:
        with self.assertRaises(EnvTemplateError):
            ResolvedEnv((("B", "1"), ("A", "2")))
        with self.assertRaises(EnvTemplateError):
            ResolvedEnv((("A", "1"), ("A", "2")))

    def test_is_frozen(self) -> None:
        result = ResolvedEnv((("A", "1"),))
        with self.assertRaises(AttributeError):
            result.values = ()  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
