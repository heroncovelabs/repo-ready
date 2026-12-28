import dataclasses
import unittest

from repo_ready.d28f_env_resolve_006 import (
    CycleError,
    EnvResolveError,
    MalformedTemplateError,
    MissingKeyError,
    Reference,
    Resolution,
    parse_template,
    resolve_environment,
    resolve_template,
)


class TestParse(unittest.TestCase):
    def test_empty_template_has_no_parts(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_literal_only(self) -> None:
        self.assertEqual(parse_template("plain $ text }"), ("plain $ text }",))

    def test_plain_reference(self) -> None:
        self.assertEqual(parse_template("${HOME}"), (Reference("HOME"),))

    def test_reference_with_default(self) -> None:
        self.assertEqual(parse_template("${PORT:-8080}"), (Reference("PORT", "8080"),))

    def test_empty_default_is_kept(self) -> None:
        self.assertEqual(parse_template("${X:-}"), (Reference("X", ""),))

    def test_literals_are_merged_around_references(self) -> None:
        self.assertEqual(
            parse_template("a${B}c${D:-e}"),
            ("a", Reference("B"), "c", Reference("D", "e")),
        )

    def test_nested_reference_in_default_is_kept_raw(self) -> None:
        self.assertEqual(
            parse_template("${A:-${B:-x}}"),
            (Reference("A", "${B:-x}"),),
        )

    def test_dollar_without_brace_is_literal(self) -> None:
        self.assertEqual(parse_template("$HOME $"), ("$HOME $",))

    def test_reference_objects_are_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Reference("A").name = "B"  # type: ignore[misc]

    def test_name_must_follow_dollar_brace(self) -> None:
        with self.assertRaises(MalformedTemplateError) as ctx:
            parse_template("${1X}")
        self.assertEqual(ctx.exception.position, 0)

    def test_empty_braces_are_malformed(self) -> None:
        with self.assertRaises(MalformedTemplateError):
            parse_template("${}")

    def test_hyphen_in_name_is_malformed(self) -> None:
        with self.assertRaises(MalformedTemplateError):
            parse_template("${A-B}")

    def test_unexpected_character_after_name_is_malformed(self) -> None:
        with self.assertRaises(MalformedTemplateError) as ctx:
            parse_template("${A:+x}")
        self.assertEqual(ctx.exception.position, 3)

    def test_unterminated_reference_reports_open_position(self) -> None:
        with self.assertRaises(MalformedTemplateError) as ctx:
            parse_template("abc ${A:-b")
        self.assertEqual(ctx.exception.position, 4)

    def test_unterminated_nested_default_is_malformed(self) -> None:
        with self.assertRaises(MalformedTemplateError):
            parse_template("${A:-${B:-x}")

    def test_malformed_nested_default_is_rejected_eagerly(self) -> None:
        with self.assertRaises(MalformedTemplateError):
            parse_template("${A:-${}}")

    def test_parse_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_template(b"${A}")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_template(None)  # type: ignore[arg-type]


class TestResolveTemplate(unittest.TestCase):
    def test_empty_template_empty_layers(self) -> None:
        self.assertEqual(resolve_template(""), Resolution("", (), ()))

    def test_literal_passes_through(self) -> None:
        self.assertEqual(resolve_template("no refs").value, "no refs")

    def test_plain_reference_substitutes_value(self) -> None:
        result = resolve_template("hi ${NAME}", [{"NAME": "ada"}])
        self.assertEqual(result, Resolution("hi ada", ("NAME",), ()))

    def test_default_used_when_unset(self) -> None:
        result = resolve_template("${PORT:-8080}", [{}])
        self.assertEqual(result, Resolution("8080", ("PORT",), ("PORT",)))

    def test_default_used_when_empty(self) -> None:
        self.assertEqual(resolve_template("${PORT:-8080}", [{"PORT": ""}]).value, "8080")

    def test_default_not_used_when_set(self) -> None:
        result = resolve_template("${PORT:-8080}", [{"PORT": "9000"}])
        self.assertEqual(result, Resolution("9000", ("PORT",), ()))

    def test_empty_default_yields_empty_string(self) -> None:
        self.assertEqual(resolve_template("[${X:-}]").value, "[]")

    def test_empty_value_without_default_is_kept(self) -> None:
        self.assertEqual(resolve_template("[${X}]", [{"X": ""}]).value, "[]")

    def test_default_may_reference_other_variable(self) -> None:
        result = resolve_template("${A:-${B:-z}}", [{"B": "bee"}])
        self.assertEqual(result.value, "bee")
        self.assertEqual(result.references, ("A", "B"))
        self.assertEqual(result.defaulted, ("A",))

    def test_nested_default_falls_back_to_literal(self) -> None:
        self.assertEqual(resolve_template("${A:-${B:-z}}", [{}]).value, "z")

    def test_later_layer_overrides_earlier(self) -> None:
        layers = [{"X": "low", "Y": "y"}, {"X": "high"}]
        self.assertEqual(resolve_template("${X}-${Y}", layers).value, "high-y")

    def test_empty_higher_layer_value_still_overrides(self) -> None:
        layers = [{"X": "low"}, {"X": ""}]
        self.assertEqual(resolve_template("${X:-fallback}", layers).value, "fallback")

    def test_value_is_itself_a_template(self) -> None:
        layers = [{"BASE": "/srv", "APP": "${BASE}/app"}]
        result = resolve_template("${APP}/bin", layers)
        self.assertEqual(result.value, "/srv/app/bin")
        self.assertEqual(result.references, ("APP", "BASE"))

    def test_references_are_unique_and_ordered(self) -> None:
        result = resolve_template("${B}${A}${B}", [{"A": "1", "B": "2"}])
        self.assertEqual(result.references, ("B", "A"))

    def test_resolution_is_deterministic(self) -> None:
        layers = [{"A": "${B}", "B": "x"}]
        self.assertEqual(resolve_template("${A}", layers), resolve_template("${A}", layers))

    def test_resolution_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            resolve_template("x").value = "y"  # type: ignore[misc]

    def test_missing_key_raises_with_name_and_path(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_template("${NOPE}", [{}])
        self.assertEqual(ctx.exception.key, "NOPE")
        self.assertEqual(ctx.exception.path, ("NOPE",))
        self.assertIn("NOPE", str(ctx.exception))

    def test_missing_key_path_through_chain(self) -> None:
        layers = [{"A": "${B}", "B": "${C}"}]
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_template("${A}", layers)
        self.assertEqual(ctx.exception.key, "C")
        self.assertEqual(ctx.exception.path, ("A", "B", "C"))

    def test_missing_key_in_default_is_reported(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_template("${A:-${B}}", [{}])
        self.assertEqual(ctx.exception.key, "B")

    def test_direct_cycle_is_detected(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_template("${A}", [{"A": "${A}"}])
        self.assertEqual(ctx.exception.path, ("A", "A"))

    def test_indirect_cycle_is_detected(self) -> None:
        layers = [{"A": "${B}", "B": "${C}", "C": "${A}"}]
        with self.assertRaises(CycleError) as ctx:
            resolve_template("${A}", layers)
        self.assertEqual(ctx.exception.path, ("A", "B", "C", "A"))

    def test_self_reference_in_default_is_cycle(self) -> None:
        with self.assertRaises(CycleError):
            resolve_template("${A:-${A}}", [{}])

    def test_shared_reference_is_not_a_cycle(self) -> None:
        layers = [{"A": "${C}", "B": "${C}", "C": "c"}]
        self.assertEqual(resolve_template("${A}${B}", layers).value, "cc")

    def test_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(EnvResolveError, ValueError))
        self.assertTrue(issubclass(CycleError, EnvResolveError))
        self.assertTrue(issubclass(MissingKeyError, EnvResolveError))
        self.assertTrue(issubclass(MalformedTemplateError, EnvResolveError))

    def test_long_chain_resolves(self) -> None:
        layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(150)}]
        layers[0]["V150"] = "end"
        self.assertEqual(resolve_template("${V0}", layers).value, "end")

    def test_malformed_template_is_reported(self) -> None:
        with self.assertRaises(MalformedTemplateError):
            resolve_template("${A", [{"A": "1"}])

    def test_template_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            resolve_template(["${A}"])  # type: ignore[arg-type]


class TestLayerValidation(unittest.TestCase):
    def test_layers_none_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", None)  # type: ignore[arg-type]

    def test_layers_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", {"A": "1"})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            resolve_template("x", "A=1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            resolve_environment(iter([{"A": "1"}]))  # type: ignore[arg-type]

    def test_layer_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [["A", "1"]])  # type: ignore[list-item]

    def test_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [{1: "a"}])  # type: ignore[dict-item]

    def test_value_must_be_str(self) -> None:
        for bad in (1, None, True, ["a"], b"a"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    resolve_template("x", [{"A": bad}])  # type: ignore[dict-item]

    def test_invalid_name_key_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_template("x", [{"BAD-NAME": "a"}])
        with self.assertRaises(ValueError):
            resolve_template("x", [{"": "a"}])
        with self.assertRaises(ValueError):
            resolve_template("x", [{"1ABC": "a"}])

    def test_unused_bad_record_is_still_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("literal", [{"UNUSED": 5}])  # type: ignore[dict-item]

    def test_empty_layers_are_allowed(self) -> None:
        self.assertEqual(resolve_template("x", []).value, "x")
        self.assertEqual(resolve_template("x", ()).value, "x")
        self.assertEqual(resolve_template("${A:-d}", []).value, "d")

    def test_empty_layer_mapping_is_allowed(self) -> None:
        self.assertEqual(resolve_template("${A:-d}", [{}]).value, "d")


class TestResolveEnvironment(unittest.TestCase):
    def test_empty_layers_give_empty_dict(self) -> None:
        self.assertEqual(resolve_environment(), {})
        self.assertEqual(resolve_environment([]), {})

    def test_empty_layer_gives_empty_dict(self) -> None:
        self.assertEqual(resolve_environment([{}]), {})

    def test_keys_are_sorted_and_resolved(self) -> None:
        layers = [{"Z": "1", "A": "${Z}-x", "M": "${A}"}]
        result = resolve_environment(layers)
        self.assertEqual(list(result), ["A", "M", "Z"])
        self.assertEqual(result, {"A": "1-x", "M": "1-x", "Z": "1"})

    def test_top_layer_wins_per_key(self) -> None:
        layers = [{"A": "low", "B": "b"}, {"A": "high"}]
        self.assertEqual(resolve_environment(layers), {"A": "high", "B": "b"})

    def test_result_is_a_new_dict(self) -> None:
        layers = [{"A": "1"}]
        result = resolve_environment(layers)
        result["A"] = "changed"
        self.assertEqual(layers[0]["A"], "1")

    def test_missing_key_in_value_is_reported(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_environment([{"A": "${NOPE}"}])
        self.assertEqual(ctx.exception.path, ("A", "NOPE"))

    def test_self_cycle_is_reported(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_environment([{"A": "${B}", "B": "${A}"}])
        self.assertEqual(ctx.exception.path, ("A", "B", "A"))

    def test_self_referencing_value_with_default_is_still_cycle(self) -> None:
        with self.assertRaises(CycleError):
            resolve_environment([{"A": "${A:-fallback}"}])

    def test_unset_name_with_default_is_not_cycle(self) -> None:
        self.assertEqual(resolve_environment([{"B": "${A:-fallback}"}]), {"B": "fallback"})

    def test_layer_validation_applies(self) -> None:
        with self.assertRaises(TypeError):
            resolve_environment([{"A": 1}])  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            resolve_environment(None)  # type: ignore[arg-type]

    def test_repeated_calls_are_identical(self) -> None:
        layers = [{"B": "${A}", "A": "a", "C": "c"}]
        self.assertEqual(resolve_environment(layers), resolve_environment(layers))


if __name__ == "__main__":
    unittest.main()
