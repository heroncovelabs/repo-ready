import unittest
from collections import OrderedDict
from types import MappingProxyType

from repo_ready.d29a_env_resolve_226 import (
    MAX_DEPTH,
    EnvCycleError,
    EnvDepthError,
    EnvMissingKeyError,
    EnvResolveError,
    EnvTemplateError,
    ResolvedEnv,
    expand_template,
    resolve_env,
)


class TestExpandTemplateHappy(unittest.TestCase):
    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(expand_template("hello world"), "hello world")

    def test_empty_text_gives_empty_string(self) -> None:
        self.assertEqual(expand_template(""), "")

    def test_reference_from_env(self) -> None:
        self.assertEqual(expand_template("${HOST}:80", {"HOST": "example"}), "example:80")

    def test_default_used_when_unset(self) -> None:
        self.assertEqual(expand_template("${PORT:-8080}"), "8080")

    def test_default_used_when_empty(self) -> None:
        self.assertEqual(expand_template("${PORT:-8080}", {"PORT": ""}), "8080")

    def test_value_overrides_default(self) -> None:
        self.assertEqual(expand_template("${PORT:-8080}", {"PORT": "9000"}), "9000")

    def test_empty_default_allowed(self) -> None:
        self.assertEqual(expand_template("a${X:-}b"), "ab")

    def test_bare_dollar_is_literal(self) -> None:
        self.assertEqual(expand_template("cost $5 and $ alone"), "cost $5 and $ alone")

    def test_stray_closing_brace_is_literal(self) -> None:
        self.assertEqual(expand_template("a } b"), "a } b")

    def test_nested_default_expanded_when_used(self) -> None:
        self.assertEqual(expand_template("${A:-${B:-deep}}"), "deep")

    def test_nested_default_uses_env_value(self) -> None:
        self.assertEqual(expand_template("${A:-${B:-deep}}", {"B": "b"}), "b")

    def test_nested_default_skipped_when_outer_set(self) -> None:
        # The inner reference would be missing, but it is never evaluated.
        self.assertEqual(expand_template("${A:-${MISSING}}", {"A": "a"}), "a")

    def test_template_key_reference(self) -> None:
        self.assertEqual(expand_template("${B}", templates={"B": "x"}), "x")

    def test_template_precedence_over_env(self) -> None:
        self.assertEqual(
            expand_template("${B}", {"B": "env"}, templates={"B": "tpl"}), "tpl"
        )

    def test_env_values_are_not_expanded(self) -> None:
        self.assertEqual(expand_template("${B}", {"B": "${C}"}), "${C}")

    def test_none_env_means_empty(self) -> None:
        self.assertEqual(expand_template("x", None), "x")

    def test_default_containing_brace_text(self) -> None:
        self.assertEqual(expand_template("${A:-{x}}"), "{x}")

    def test_default_containing_dollar_literal(self) -> None:
        self.assertEqual(expand_template("${A:-$5}"), "$5")


class TestExpandTemplateErrors(unittest.TestCase):
    def test_non_string_text_rejected(self) -> None:
        with self.assertRaises(TypeError):
            expand_template(None)  # type: ignore[arg-type]

    def test_bytes_text_rejected(self) -> None:
        with self.assertRaises(TypeError):
            expand_template(b"${A}")  # type: ignore[arg-type]

    def test_non_mapping_env_rejected(self) -> None:
        with self.assertRaises(TypeError):
            expand_template("x", ["A"])  # type: ignore[arg-type]

    def test_non_str_env_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            expand_template("x", {1: "a"})  # type: ignore[dict-item]

    def test_non_str_env_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            expand_template("x", {"A": 1})  # type: ignore[dict-item]

    def test_list_env_value_rejected_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            expand_template("x", {"A": ["a"]})  # type: ignore[dict-item]

    def test_bool_env_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            expand_template("x", {"A": True})  # type: ignore[dict-item]

    def test_non_mapping_templates_rejected(self) -> None:
        with self.assertRaises(TypeError):
            expand_template("x", templates=[("A", "b")])  # type: ignore[arg-type]

    def test_invalid_template_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            expand_template("x", templates={"1BAD": "v"})

    def test_missing_name_raises(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            expand_template("${NOPE}")
        self.assertEqual(ctx.exception.missing, (("<template>", "NOPE"),))

    def test_missing_names_sorted_and_unique(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            expand_template("${Z} ${A} ${Z}")
        self.assertEqual(
            ctx.exception.missing, (("<template>", "A"), ("<template>", "Z"))
        )

    def test_missing_error_message_names_variable_not_value(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            expand_template("${NOPE}", {"OTHER": "s3cret-value"})
        self.assertIn("NOPE", str(ctx.exception))
        self.assertNotIn("s3cret-value", str(ctx.exception))

    def test_unterminated_reference_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            expand_template("${A")

    def test_unterminated_default_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            expand_template("${A:-x")

    def test_empty_name_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            expand_template("${}")

    def test_name_starting_with_digit_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            expand_template("${1A}")

    def test_name_with_bad_character_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            expand_template("${A-B}")

    def test_wrong_separator_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            expand_template("${A:+x}")

    def test_unterminated_nested_default_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            expand_template("${A:-${B:-x}")

    def test_all_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(EnvResolveError, ValueError))
        self.assertTrue(issubclass(EnvTemplateError, EnvResolveError))
        self.assertTrue(issubclass(EnvCycleError, EnvResolveError))
        self.assertTrue(issubclass(EnvMissingKeyError, EnvResolveError))
        self.assertTrue(issubclass(EnvDepthError, EnvResolveError))


class TestResolveEnvHappy(unittest.TestCase):
    def test_empty_templates_gives_empty_result(self) -> None:
        result = resolve_env({})
        self.assertEqual(result, ResolvedEnv(()))
        self.assertEqual(result.as_dict(), {})

    def test_single_literal(self) -> None:
        self.assertEqual(resolve_env({"A": "x"}).values, (("A", "x"),))

    def test_results_sorted_by_name(self) -> None:
        result = resolve_env({"Z": "1", "A": "2", "M": "3"})
        self.assertEqual([name for name, _ in result.values], ["A", "M", "Z"])

    def test_insertion_order_does_not_change_result(self) -> None:
        first = resolve_env({"A": "1", "B": "2"})
        second = resolve_env({"B": "2", "A": "1"})
        self.assertEqual(first, second)

    def test_layered_chain(self) -> None:
        result = resolve_env({"A": "${B}/x", "B": "${C}/y", "C": "root"})
        self.assertEqual(
            result.as_dict(), {"A": "root/y/x", "B": "root/y", "C": "root"}
        )

    def test_layered_default_to_template(self) -> None:
        result = resolve_env({"URL": "${HOST:-${BASE}}", "BASE": "http://b"})
        self.assertEqual(result.as_dict()["URL"], "http://b")

    def test_env_layer_used_for_plain_names(self) -> None:
        result = resolve_env({"A": "${HOME_DIR}/cfg"}, {"HOME_DIR": "/home/u"})
        self.assertEqual(result.as_dict(), {"A": "/home/u/cfg"})

    def test_template_overrides_env_of_same_name(self) -> None:
        result = resolve_env({"A": "tpl"}, {"A": "env"})
        self.assertEqual(result.as_dict(), {"A": "tpl"})

    def test_env_empty_value_triggers_default(self) -> None:
        result = resolve_env({"A": "${B:-fallback}"}, {"B": ""})
        self.assertEqual(result.as_dict(), {"A": "fallback"})

    def test_shared_dependency_expanded_once_and_reused(self) -> None:
        templates = {"A": "${C}", "B": "${C}", "C": "${D}", "D": "end"}
        self.assertEqual(
            resolve_env(templates).as_dict(),
            {"A": "end", "B": "end", "C": "end", "D": "end"},
        )

    def test_mapping_proxy_and_ordered_dict_accepted(self) -> None:
        proxy = MappingProxyType({"A": "1"})
        ordered = OrderedDict([("B", "${A}")])
        result = resolve_env(ordered, proxy)
        self.assertEqual(result.as_dict(), {"B": "1"})

    def test_none_env_accepted(self) -> None:
        self.assertEqual(resolve_env({"A": "x"}, None).as_dict(), {"A": "x"})

    def test_empty_string_value_kept(self) -> None:
        self.assertEqual(resolve_env({"A": ""}).as_dict(), {"A": ""})

    def test_missing_with_default_resolves(self) -> None:
        self.assertEqual(resolve_env({"A": "${NOPE:-d}"}).as_dict(), {"A": "d"})

    def test_missing_default_nested_missing_in_unused_branch_ok(self) -> None:
        result = resolve_env({"A": "${B:-${NOPE}}", "B": "set"})
        self.assertEqual(result.as_dict()["A"], "set")

    def test_default_with_dollar_text_kept(self) -> None:
        self.assertEqual(resolve_env({"A": "${B:-$x}"}).as_dict(), {"A": "$x"})

    def test_self_reference_with_default_is_cycle(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env({"A": "${A:-x}"})

    def test_many_keys_deterministic(self) -> None:
        templates = {f"K{i:03d}": f"${{K{i - 1:03d}:-base}}" for i in range(1, 50)}
        templates["K000"] = "zero"
        first = resolve_env(templates)
        second = resolve_env(dict(reversed(list(templates.items()))))
        self.assertEqual(first, second)
        self.assertEqual(first.as_dict()["K049"], "zero")


class TestResolvedEnv(unittest.TestCase):
    def test_default_is_empty(self) -> None:
        self.assertEqual(ResolvedEnv().values, ())

    def test_as_dict_returns_copy(self) -> None:
        result = ResolvedEnv((("A", "1"),))
        copy = result.as_dict()
        copy["A"] = "changed"
        self.assertEqual(result.as_dict(), {"A": "1"})

    def test_values_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            ResolvedEnv([("A", "1")])  # type: ignore[arg-type]

    def test_pair_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            ResolvedEnv((["A", "1"],))  # type: ignore[arg-type]

    def test_pair_length_checked(self) -> None:
        with self.assertRaises(TypeError):
            ResolvedEnv((("A", "1", "2"),))  # type: ignore[arg-type]

    def test_pair_members_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            ResolvedEnv(((1, "1"),))  # type: ignore[arg-type]

    def test_pair_value_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            ResolvedEnv((("A", None),))  # type: ignore[arg-type]

    def test_invalid_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ResolvedEnv((("a-b", "1"),))

    def test_unsorted_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ResolvedEnv((("B", "1"), ("A", "2")))

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ResolvedEnv((("A", "1"), ("A", "2")))

    def test_is_frozen(self) -> None:
        result = ResolvedEnv()
        with self.assertRaises(AttributeError):
            result.values = (("A", "1"),)  # type: ignore[misc]


class TestResolveEnvErrors(unittest.TestCase):
    def test_templates_not_mapping_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([("A", "1")])  # type: ignore[arg-type]

    def test_templates_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env(None)  # type: ignore[arg-type]

    def test_templates_empty_list_rejected_not_defaulted(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([])  # type: ignore[arg-type]

    def test_templates_empty_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("")  # type: ignore[arg-type]

    def test_template_key_not_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({1: "x"})  # type: ignore[dict-item]

    def test_template_value_not_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": ["x"]})  # type: ignore[dict-item]

    def test_template_value_int_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": 5})  # type: ignore[dict-item]

    def test_template_value_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": b"x"})  # type: ignore[dict-item]

    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env({"": "x"})

    def test_key_with_dash_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env({"A-B": "x"})

    def test_key_with_space_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env({"A B": "x"})

    def test_key_leading_digit_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env({"9A": "x"})

    def test_env_not_mapping_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, ("A",))  # type: ignore[arg-type]

    def test_env_key_not_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, {2: "v"})  # type: ignore[dict-item]

    def test_env_value_not_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, {"B": None})  # type: ignore[dict-item]

    def test_env_value_dict_rejected_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, {"B": {"c": "d"}})  # type: ignore[dict-item]

    def test_env_value_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, {"B": 1.5})  # type: ignore[dict-item]

    def test_env_value_huge_int_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, {"B": 10**400})  # type: ignore[dict-item]

    def test_malformed_template_value_raises(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A": "${B"})

    def test_missing_names_reported_with_location(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env({"A": "${X}", "B": "${Y:-ok}", "C": "${X}"})
        self.assertEqual(ctx.exception.missing, (("A", "X"), ("C", "X")))

    def test_missing_collects_all_keys_before_raising(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env({"A": "${P}", "B": "${Q}"})
        self.assertEqual(ctx.exception.missing, (("A", "P"), ("B", "Q")))

    def test_missing_via_template_chain_reported_at_top_key(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env({"A": "${B}", "B": "${GONE}"})
        self.assertIn(("A", "GONE"), ctx.exception.missing)
        self.assertIn(("B", "GONE"), ctx.exception.missing)

    def test_missing_name_message_has_no_values(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env({"A": "${GONE}", "B": "tok-value-xyz"})
        self.assertNotIn("tok-value-xyz", str(ctx.exception))

    def test_two_cycle_reports_chain(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"A": "${B}", "B": "${A}"})
        self.assertEqual(ctx.exception.chain, ("A", "B", "A"))

    def test_cycle_chain_starts_at_repeated_key(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"ROOT": "${X}", "X": "${Y}", "Y": "${X}"})
        self.assertEqual(ctx.exception.chain, ("X", "Y", "X"))

    def test_cycle_through_default_detected(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env({"A": "${B:-${A}}", "B": "${A}"})

    def test_self_reference_is_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"A": "${A}"})
        self.assertEqual(ctx.exception.chain, ("A", "A"))

    def test_cycle_message_names_keys(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"A": "${B}", "B": "${A}"})
        self.assertIn("A -> B -> A", str(ctx.exception))

    def test_depth_limit_enforced(self) -> None:
        templates = {f"K{i:04d}": f"${{K{i + 1:04d}}}" for i in range(MAX_DEPTH + 5)}
        templates[f"K{MAX_DEPTH + 5:04d}"] = "end"
        with self.assertRaises(EnvDepthError):
            resolve_env(templates)

    def test_chain_at_depth_limit_resolves(self) -> None:
        length = MAX_DEPTH - 2
        templates = {f"K{i:04d}": f"${{K{i + 1:04d}}}" for i in range(length)}
        templates[f"K{length:04d}"] = "end"
        result = resolve_env(templates)
        self.assertEqual(result.as_dict()["K0000"], "end")

    def test_deeply_nested_default_hits_depth_limit(self) -> None:
        text = "${A:-" * (MAX_DEPTH + 5) + "x" + "}" * (MAX_DEPTH + 5)
        with self.assertRaises(EnvDepthError):
            resolve_env({"B": text})

    def test_deeply_nested_default_within_limit_ok(self) -> None:
        depth = 10
        text = "${A:-" * depth + "x" + "}" * depth
        self.assertEqual(resolve_env({"B": text}).as_dict(), {"B": "x"})


if __name__ == "__main__":
    unittest.main()
