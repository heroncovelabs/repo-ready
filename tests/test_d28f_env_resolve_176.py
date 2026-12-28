import dataclasses
import unittest

from repo_ready import d28f_env_resolve_176 as mod
from repo_ready.d28f_env_resolve_176 import (
    MAX_NESTING,
    MAX_REFERENCE_DEPTH,
    EnvCycleError,
    EnvMissingKeyError,
    EnvResolveError,
    EnvTemplateError,
    Literal,
    Reference,
    find_missing_keys,
    merge_layers,
    parse_template,
    resolve_env,
    resolve_template,
)


class TestParseTemplate(unittest.TestCase):
    def test_plain_text_is_single_literal(self) -> None:
        self.assertEqual(parse_template("hello world"), (Literal("hello world"),))

    def test_empty_template_has_no_segments(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_plain_reference(self) -> None:
        self.assertEqual(parse_template("${HOME}"), (Reference("HOME", None),))

    def test_reference_with_default(self) -> None:
        self.assertEqual(
            parse_template("${PORT:-8080}"),
            (Reference("PORT", (Literal("8080"),)),),
        )

    def test_empty_default_is_empty_tuple_not_none(self) -> None:
        self.assertEqual(parse_template("${A:-}"), (Reference("A", ()),))

    def test_dollar_without_brace_is_literal(self) -> None:
        self.assertEqual(parse_template("cost $5 and $ alone"), (Literal("cost $5 and $ alone"),))

    def test_stray_closing_brace_outside_default_is_literal(self) -> None:
        self.assertEqual(parse_template("a}b"), (Literal("a}b"),))

    def test_nested_default_parses_as_segments(self) -> None:
        parsed = parse_template("${A:-x${B:-y}z}")
        self.assertEqual(
            parsed,
            (
                Reference(
                    "A",
                    (Literal("x"), Reference("B", (Literal("y"),)), Literal("z")),
                ),
            ),
        )

    def test_mixed_literals_and_references_keep_order(self) -> None:
        self.assertEqual(
            parse_template("a${X}b${Y:-c}"),
            (Literal("a"), Reference("X", None), Literal("b"), Reference("Y", (Literal("c"),))),
        )

    def test_rejects_non_str(self) -> None:
        for bad in (None, b"${A}", 1, ["${A}"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_template(bad)  # type: ignore[arg-type]

    def test_unterminated_reference(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${NAME")

    def test_unterminated_default(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${NAME:-abc")

    def test_unterminated_nested_default(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${A:-${B:-x}")

    def test_invalid_name_starting_with_digit(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${1X}")

    def test_empty_name(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${}")

    def test_name_with_hyphen_is_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${MY-VAR}")

    def test_unsupported_operator(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${A:+x}")

    def test_nesting_limit_is_enforced(self) -> None:
        deep = "${A:-" * MAX_NESTING + "x" + "}" * MAX_NESTING
        parse_template(deep)  # exactly at the limit is fine
        too_deep = "${A:-" * (MAX_NESTING + 1) + "x" + "}" * (MAX_NESTING + 1)
        with self.assertRaises(EnvTemplateError):
            parse_template(too_deep)

    def test_segments_are_frozen_dataclasses(self) -> None:
        segment = parse_template("${A}")[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            segment.name = "B"  # type: ignore[misc]


class TestMergeLayers(unittest.TestCase):
    def test_later_layer_overrides_earlier(self) -> None:
        merged = merge_layers([{"A": "1", "B": "base"}, {"B": "local"}])
        self.assertEqual(merged, {"A": "1", "B": "local"})

    def test_result_is_sorted_by_key(self) -> None:
        merged = merge_layers([{"Z": "1", "A": "2"}, {"M": "3"}])
        self.assertEqual(list(merged), ["A", "M", "Z"])

    def test_empty_layer_list_gives_empty_dict(self) -> None:
        self.assertEqual(merge_layers([]), {})

    def test_empty_mapping_layer_is_allowed(self) -> None:
        self.assertEqual(merge_layers([{}, {"A": ""}]), {"A": ""})

    def test_result_is_a_new_dict(self) -> None:
        source = {"A": "1"}
        merged = merge_layers([source])
        merged["A"] = "changed"
        self.assertEqual(source, {"A": "1"})

    def test_rejects_string_as_layers(self) -> None:
        with self.assertRaises(TypeError):
            merge_layers("A=1")  # type: ignore[arg-type]

    def test_rejects_non_sequence_layers(self) -> None:
        with self.assertRaises(TypeError):
            merge_layers({"A": "1"})  # type: ignore[arg-type]

    def test_rejects_non_mapping_layer(self) -> None:
        with self.assertRaises(TypeError):
            merge_layers([{"A": "1"}, ["B", "2"]])  # type: ignore[list-item]

    def test_rejects_non_str_key_without_hashing_it(self) -> None:
        with self.assertRaises(TypeError):
            merge_layers([{["A"]: "1"}])  # type: ignore[dict-item]

    def test_rejects_invalid_key(self) -> None:
        with self.assertRaises(EnvTemplateError):
            merge_layers([{"BAD-KEY": "1"}])

    def test_rejects_non_str_value(self) -> None:
        for bad in (1, None, ["x"], b"x", True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                merge_layers([{"A": bad}])  # type: ignore[dict-item]

    def test_rejects_nul_in_value(self) -> None:
        with self.assertRaises(EnvResolveError):
            merge_layers([{"A": "x\x00y"}])


class TestResolveTemplate(unittest.TestCase):
    def test_no_references_returns_text(self) -> None:
        self.assertEqual(resolve_template("plain $ text", []), "plain $ text")

    def test_set_variable_is_substituted(self) -> None:
        self.assertEqual(resolve_template("http://${HOST}:${PORT:-80}", [{"HOST": "h", "PORT": "8080"}]),
                         "http://h:8080")

    def test_default_used_when_unset(self) -> None:
        self.assertEqual(resolve_template("${PORT:-8080}", [{}]), "8080")

    def test_default_used_when_empty(self) -> None:
        self.assertEqual(resolve_template("${PORT:-8080}", [{"PORT": ""}]), "8080")

    def test_empty_default_gives_empty_string(self) -> None:
        self.assertEqual(resolve_template("[${A:-}]", [{}]), "[]")

    def test_set_value_wins_over_default(self) -> None:
        self.assertEqual(resolve_template("${A:-x}", [{"A": "y"}]), "y")

    def test_empty_value_without_default_is_empty(self) -> None:
        self.assertEqual(resolve_template("[${A}]", [{"A": ""}]), "[]")

    def test_values_are_expanded_recursively(self) -> None:
        layers = [{"ROOT": "/srv", "DATA": "${ROOT}/data", "LOG": "${DATA}/log"}]
        self.assertEqual(resolve_template("${LOG}", layers), "/srv/data/log")

    def test_layers_are_applied_before_expansion(self) -> None:
        layers = [{"ROOT": "/base", "DATA": "${ROOT}/d"}, {"ROOT": "/override"}]
        self.assertEqual(resolve_template("${DATA}", layers), "/override/d")

    def test_nested_default_uses_inner_reference(self) -> None:
        self.assertEqual(resolve_template("${A:-${B:-fallback}}", [{}]), "fallback")
        self.assertEqual(resolve_template("${A:-${B:-fallback}}", [{"B": "b"}]), "b")

    def test_default_references_a_set_variable(self) -> None:
        self.assertEqual(resolve_template("${A:-${B}}", [{"B": "bee"}]), "bee")

    def test_default_is_not_used_when_value_is_set_even_if_default_is_missing(self) -> None:
        # The default is never expanded when the variable is set, so its
        # missing reference must not raise.
        self.assertEqual(resolve_template("${A:-${NOPE}}", [{"A": "ok"}]), "ok")

    def test_value_that_expands_to_empty_triggers_default(self) -> None:
        layers = [{"EMPTY": "", "X": "${EMPTY}"}]
        self.assertEqual(resolve_template("${X:-dflt}", layers), "dflt")

    def test_missing_variable_raises_with_key(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_template("${NOPE}", [{}])
        self.assertEqual(ctx.exception.key, "NOPE")
        self.assertEqual(ctx.exception.path, ())
        self.assertIn("NOPE", str(ctx.exception))

    def test_missing_variable_reports_reference_path(self) -> None:
        layers = [{"A": "${B}", "B": "${C}"}]
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_template("${A}", layers)
        self.assertEqual(ctx.exception.key, "C")
        self.assertEqual(ctx.exception.path, ("A", "B"))
        self.assertIn("A -> B", str(ctx.exception))

    def test_self_reference_is_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_template("${A}", [{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_two_variable_cycle_reports_loop(self) -> None:
        layers = [{"A": "x${B}", "B": "${C}", "C": "${A}"}]
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_template("${A}", layers)
        self.assertEqual(ctx.exception.cycle, ("A", "B", "C", "A"))
        self.assertIn("A -> B -> C -> A", str(ctx.exception))

    def test_cycle_inside_default_is_detected(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_template("${A:-x}", [{"A": "${B:-${A}}"}])

    def test_cycle_is_not_masked_by_default(self) -> None:
        # A set variable with a cyclic value still raises even when a default exists.
        with self.assertRaises(EnvCycleError):
            resolve_template("${A:-x}", [{"A": "${A}"}])

    def test_reference_chain_longer_than_limit_raises(self) -> None:
        count = MAX_REFERENCE_DEPTH + 5
        layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(count)}]
        layers[0][f"V{count}"] = "end"
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_template("${V0}", layers)
        self.assertNotIsInstance(ctx.exception, EnvCycleError)

    def test_reference_chain_at_limit_resolves(self) -> None:
        count = MAX_REFERENCE_DEPTH - 2
        layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(count)}]
        layers[0][f"V{count}"] = "end"
        self.assertEqual(resolve_template("${V0}", layers), "end")

    def test_rejects_non_str_template(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template(None, [{}])  # type: ignore[arg-type]

    def test_rejects_bad_layers(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("${A}", "A=1")  # type: ignore[arg-type]

    def test_errors_are_value_errors(self) -> None:
        for exc in (EnvTemplateError, EnvCycleError, EnvMissingKeyError):
            self.assertTrue(issubclass(exc, EnvResolveError))
            self.assertTrue(issubclass(exc, ValueError))


class TestResolveEnv(unittest.TestCase):
    def test_empty_layers_and_no_names_gives_empty_dict(self) -> None:
        self.assertEqual(resolve_env([]), {})

    def test_empty_layer_with_empty_names_gives_empty_dict(self) -> None:
        self.assertEqual(resolve_env([{}], []), {})

    def test_resolves_everything_sorted(self) -> None:
        layers = [{"C": "${A}-c", "A": "a", "B": "${MISSING:-b}"}]
        self.assertEqual(list(resolve_env(layers)), ["A", "B", "C"])
        self.assertEqual(resolve_env(layers), {"A": "a", "B": "b", "C": "a-c"})

    def test_names_selects_subset_in_sorted_order(self) -> None:
        layers = [{"A": "1", "B": "2", "C": "3"}]
        self.assertEqual(resolve_env(layers, ["C", "A"]), {"A": "1", "C": "3"})

    def test_duplicate_names_are_ignored(self) -> None:
        self.assertEqual(resolve_env([{"A": "1"}], ["A", "A"]), {"A": "1"})

    def test_requested_undefined_name_is_missing(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env([{"A": "1"}], ["B"])
        self.assertEqual(ctx.exception.key, "B")

    def test_requested_name_with_default_is_still_missing_key(self) -> None:
        # Defaults apply only inside templates, not to requested names.
        with self.assertRaises(EnvMissingKeyError):
            resolve_env([{}], ["B"])

    def test_cycle_in_any_variable_raises(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env([{"OK": "1", "A": "${B}", "B": "${A}"}])

    def test_cycle_not_reached_when_names_avoid_it(self) -> None:
        self.assertEqual(resolve_env([{"OK": "1", "A": "${B}", "B": "${A}"}], ["OK"]), {"OK": "1"})

    def test_missing_variable_in_value_raises(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env([{"A": "${NOPE}"}])
        self.assertEqual(ctx.exception.path, ("A",))

    def test_rejects_string_names(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": "1"}], "A")  # type: ignore[arg-type]

    def test_rejects_non_str_name_items(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": "1"}], [["A"]])  # type: ignore[list-item]

    def test_rejects_invalid_name_item(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env([{"A": "1"}], ["A-B"])

    def test_rejects_non_sequence_names(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": "1"}], {"A": 1})  # type: ignore[arg-type]

    def test_result_is_deterministic(self) -> None:
        layers = [{"B": "${A}", "A": "x", "C": "${B}${A}"}]
        self.assertEqual(resolve_env(layers), resolve_env(layers))


class TestFindMissingKeys(unittest.TestCase):
    def test_no_missing_keys(self) -> None:
        self.assertEqual(find_missing_keys([{"A": "1"}]), ())

    def test_collects_all_missing_names_sorted_and_unique(self) -> None:
        layers = [{"A": "${Z}${Y}", "B": "${Y}"}]
        self.assertEqual(find_missing_keys(layers), ("Y", "Z"))

    def test_default_suppresses_missing_report(self) -> None:
        self.assertEqual(find_missing_keys([{}]), ())
        self.assertEqual(find_missing_keys([{"A": "${B:-x}"}]), ())

    def test_missing_name_inside_unused_default_is_not_reported(self) -> None:
        self.assertEqual(find_missing_keys([{"A": "1", "B": "${A:-${NOPE}}"}], ["B"]), ())

    def test_missing_name_inside_used_default_is_reported(self) -> None:
        self.assertEqual(find_missing_keys([{"B": "${A:-${NOPE}}"}], ["B"]), ("NOPE",))

    def test_requested_undefined_name_is_reported(self) -> None:
        self.assertEqual(find_missing_keys([{"A": "1"}], ["A", "Q"]), ("Q",))

    def test_cycles_still_raise(self) -> None:
        with self.assertRaises(EnvCycleError):
            find_missing_keys([{"A": "${A}"}])

    def test_rejects_bad_names(self) -> None:
        with self.assertRaises(TypeError):
            find_missing_keys([{}], [1])  # type: ignore[list-item]


class TestErrorTypes(unittest.TestCase):
    def test_cycle_error_attributes(self) -> None:
        err = EnvCycleError(("A", "B", "A"))
        self.assertEqual(err.cycle, ("A", "B", "A"))

    def test_missing_key_error_attributes_without_path(self) -> None:
        err = EnvMissingKeyError("K", ())
        self.assertEqual((err.key, err.path), ("K", ()))
        self.assertEqual(str(err), "missing variable 'K'")

    def test_module_exports(self) -> None:
        for name in mod.__all__:
            self.assertTrue(hasattr(mod, name), name)


if __name__ == "__main__":
    unittest.main()
