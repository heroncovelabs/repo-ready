import unittest
from types import MappingProxyType

from repo_ready.d29a_env_resolve_016 import (
    MAX_DEPTH,
    CycleError,
    EnvResolveError,
    MalformedTemplateError,
    MissingKeyError,
    Reference,
    find_missing,
    parse_template,
    resolve_env,
    resolve_mapping,
)


class TestParseTemplate(unittest.TestCase):
    def test_empty_template_parses_to_nothing(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_plain_text_is_one_literal(self) -> None:
        self.assertEqual(parse_template("plain $ text } here"), ("plain $ text } here",))

    def test_bare_reference(self) -> None:
        self.assertEqual(parse_template("${HOST}"), (Reference("HOST", None),))

    def test_reference_with_default_and_surrounding_text(self) -> None:
        self.assertEqual(
            parse_template("a${PORT:-8080}b"),
            ("a", Reference("PORT", "8080"), "b"),
        )

    def test_empty_default_is_kept(self) -> None:
        self.assertEqual(parse_template("${X:-}"), (Reference("X", ""),))

    def test_nested_default_is_kept_raw(self) -> None:
        self.assertEqual(
            parse_template("${A:-x${B:-y}z}"),
            (Reference("A", "x${B:-y}z"),),
        )

    def test_unterminated_reference_is_malformed(self) -> None:
        with self.assertRaises(MalformedTemplateError) as ctx:
            parse_template("abc ${HOST")
        self.assertEqual(ctx.exception.position, 4)

    def test_unterminated_default_is_malformed(self) -> None:
        with self.assertRaises(MalformedTemplateError):
            parse_template("${A:-b")

    def test_unterminated_nested_default_is_malformed(self) -> None:
        with self.assertRaises(MalformedTemplateError):
            parse_template("${A:-${B:-c}")

    def test_name_must_start_with_letter_or_underscore(self) -> None:
        with self.assertRaises(MalformedTemplateError):
            parse_template("${1ABC}")

    def test_empty_name_is_malformed(self) -> None:
        with self.assertRaises(MalformedTemplateError):
            parse_template("${:-x}")

    def test_bad_character_after_name_is_malformed(self) -> None:
        with self.assertRaises(MalformedTemplateError) as ctx:
            parse_template("${NAME-x}")
        self.assertIn("':-'", ctx.exception.reason)

    def test_non_str_template_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_template(b"${A}")  # type: ignore[arg-type]

    def test_malformed_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(MalformedTemplateError, EnvResolveError))
        self.assertTrue(issubclass(EnvResolveError, ValueError))


class TestResolveEnv(unittest.TestCase):
    def test_plain_reference_uses_value(self) -> None:
        self.assertEqual(resolve_env("host=${HOST}", {"HOST": "db"}), "host=db")

    def test_set_value_wins_over_default(self) -> None:
        self.assertEqual(resolve_env("${PORT:-8080}", {"PORT": "9000"}), "9000")

    def test_unset_value_uses_default(self) -> None:
        self.assertEqual(resolve_env("${PORT:-8080}", {}), "8080")

    def test_empty_value_uses_default(self) -> None:
        self.assertEqual(resolve_env("${PORT:-8080}", {"PORT": ""}), "8080")

    def test_empty_value_without_default_is_kept(self) -> None:
        self.assertEqual(resolve_env("[${OPT}]", {"OPT": ""}), "[]")

    def test_empty_default_yields_empty_string(self) -> None:
        self.assertEqual(resolve_env("[${OPT:-}]", {}), "[]")

    def test_empty_template_gives_empty_string(self) -> None:
        self.assertEqual(resolve_env("", {}), "")

    def test_template_without_references_is_unchanged(self) -> None:
        self.assertEqual(resolve_env("a $b } c", {}), "a $b } c")

    def test_nested_default_resolves_inner_reference(self) -> None:
        self.assertEqual(resolve_env("${A:-${B:-deep}}", {}), "deep")
        self.assertEqual(resolve_env("${A:-${B:-deep}}", {"B": "set"}), "set")

    def test_default_is_not_evaluated_when_value_is_set(self) -> None:
        # ${MISSING} inside an unused default must not be reported.
        self.assertEqual(resolve_env("${A:-${MISSING}}", {"A": "ok"}), "ok")

    def test_missing_key_raises_with_name(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_env("${ZETA}", {})
        self.assertEqual(ctx.exception.missing, ("ZETA",))
        self.assertIn("ZETA", str(ctx.exception))

    def test_all_missing_keys_are_reported_sorted_and_unique(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_env("${B} ${A} ${B} ${C:-ok}", {})
        self.assertEqual(ctx.exception.missing, ("A", "B"))

    def test_missing_key_inside_default_is_reported(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_env("${A:-${NEEDED}}", {})
        self.assertEqual(ctx.exception.missing, ("NEEDED",))

    def test_malformed_template_is_raised_through(self) -> None:
        with self.assertRaises(MalformedTemplateError):
            resolve_env("${OPEN", {})

    def test_mapping_proxy_env_is_accepted(self) -> None:
        self.assertEqual(resolve_env("${A}", MappingProxyType({"A": "x"})), "x")

    def test_env_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("${A}", [("A", "x")])  # type: ignore[arg-type]

    def test_env_none_is_type_error_not_treated_as_empty(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("${A:-x}", None)  # type: ignore[arg-type]

    def test_env_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("x", {1: "a"})  # type: ignore[dict-item]

    def test_env_value_must_be_str(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            resolve_env("x", {"A": ["list"]})  # type: ignore[dict-item]
        self.assertIn("'A'", str(ctx.exception))

    def test_env_value_none_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("${A:-x}", {"A": None})  # type: ignore[dict-item]

    def test_env_value_bool_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("${A}", {"A": False})  # type: ignore[dict-item]

    def test_bad_key_rejected_even_when_unused(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("plain", {None: "x"})  # type: ignore[dict-item]

    def test_template_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env(None, {})  # type: ignore[arg-type]

    def test_template_list_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env(["${A}"], {})  # type: ignore[arg-type]

    def test_huge_nesting_raises_clean_error(self) -> None:
        template = "x"
        for _ in range(MAX_DEPTH + 5):
            template = "${A:-" + template + "}"
        with self.assertRaises(EnvResolveError):
            resolve_env(template, {})


class TestFindMissing(unittest.TestCase):
    def test_no_missing_returns_empty_tuple(self) -> None:
        self.assertEqual(find_missing("${A:-1}", {}), ())

    def test_missing_names_sorted_and_unique(self) -> None:
        self.assertEqual(find_missing("${Z} ${A} ${Z}", {}), ("A", "Z"))

    def test_does_not_raise_for_missing(self) -> None:
        self.assertEqual(find_missing("${Q}", {"Q": "set"}), ())

    def test_validates_env_types(self) -> None:
        with self.assertRaises(TypeError):
            find_missing("${A}", {"A": 1})  # type: ignore[dict-item]

    def test_validates_template_type(self) -> None:
        with self.assertRaises(TypeError):
            find_missing(1, {})  # type: ignore[arg-type]


class TestResolveMapping(unittest.TestCase):
    def test_empty_layer_gives_empty_dict(self) -> None:
        self.assertEqual(resolve_mapping({}), {})

    def test_result_is_sorted_by_key(self) -> None:
        result = resolve_mapping({"C": "3", "A": "1", "B": "2"})
        self.assertEqual(list(result), ["A", "B", "C"])

    def test_literal_values_pass_through(self) -> None:
        self.assertEqual(resolve_mapping({"A": "plain"}), {"A": "plain"})

    def test_base_layer_supplies_unknown_names(self) -> None:
        result = resolve_mapping({"URL": "http://${HOST}:${PORT:-80}"}, {"HOST": "h"})
        self.assertEqual(result, {"URL": "http://h:80"})

    def test_none_base_is_no_layer(self) -> None:
        with self.assertRaises(MissingKeyError):
            resolve_mapping({"A": "${B}"}, None)

    def test_empty_base_is_accepted_and_empty(self) -> None:
        with self.assertRaises(MissingKeyError):
            resolve_mapping({"A": "${B}"}, {})

    def test_same_layer_reference_is_resolved_recursively(self) -> None:
        result = resolve_mapping({"A": "${B}-a", "B": "${C}-b", "C": "c"})
        self.assertEqual(result, {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_layer_overrides_base_for_same_name(self) -> None:
        result = resolve_mapping({"A": "${B}", "B": "layer"}, {"B": "base"})
        self.assertEqual(result["A"], "layer")

    def test_default_applies_when_layer_value_is_empty(self) -> None:
        result = resolve_mapping({"A": "", "B": "${A:-fallback}"})
        self.assertEqual(result["B"], "fallback")

    def test_direct_cycle_raises_with_path(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_mapping({"A": "${B}", "B": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_self_cycle_raises(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_mapping({"A": "x${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_longer_cycle_path_starts_at_entry_point(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_mapping({"A": "${B}", "B": "${C}", "C": "${B}"})
        self.assertEqual(ctx.exception.cycle, ("B", "C", "B"))

    def test_cycle_inside_unused_default_is_not_followed(self) -> None:
        result = resolve_mapping({"A": "${B:-${A}}", "B": "ok"})
        self.assertEqual(result, {"A": "ok", "B": "ok"})

    def test_cycle_through_default_is_detected_when_used(self) -> None:
        with self.assertRaises(CycleError):
            resolve_mapping({"A": "${B:-${A}}", "B": ""})

    def test_missing_keys_across_layer_reported_together(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_mapping({"A": "${X}", "B": "${Y}", "C": "${X:-ok}"}, {})
        self.assertEqual(ctx.exception.missing, ("X", "Y"))

    def test_invalid_template_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_mapping({"bad-name": "x"})

    def test_empty_template_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_mapping({"": "x"})

    def test_non_str_name_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_mapping({1: "x"})  # type: ignore[dict-item]

    def test_non_str_value_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_mapping({"A": ["x"]})  # type: ignore[dict-item]

    def test_non_mapping_layer_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_mapping([("A", "x")])  # type: ignore[arg-type]

    def test_non_mapping_base_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_mapping({"A": "x"}, ["B"])  # type: ignore[arg-type]

    def test_base_values_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_mapping({"A": "x"}, {"B": 3})  # type: ignore[dict-item]

    def test_malformed_template_in_layer_raises(self) -> None:
        with self.assertRaises(MalformedTemplateError):
            resolve_mapping({"A": "${OPEN"})

    def test_deep_chain_raises_clean_error_instead_of_recursion(self) -> None:
        layer = {f"K{i}": "${K%d}" % (i + 1) for i in range(MAX_DEPTH + 10)}
        layer[f"K{MAX_DEPTH + 10}"] = "end"
        with self.assertRaises(EnvResolveError):
            resolve_mapping(layer)

    def test_chain_within_limit_resolves(self) -> None:
        layer = {f"K{i}": "${K%d}" % (i + 1) for i in range(10)}
        layer["K10"] = "end"
        self.assertEqual(resolve_mapping(layer)["K0"], "end")

    def test_output_is_deterministic(self) -> None:
        layer = {"B": "${A}", "A": "${C:-x}", "C": ""}
        first = resolve_mapping(layer)
        for _ in range(3):
            self.assertEqual(resolve_mapping(layer), first)


if __name__ == "__main__":
    unittest.main()
