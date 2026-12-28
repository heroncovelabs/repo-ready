import unittest

from repo_ready.d28f_env_resolve_036 import (
    EnvCycleError,
    EnvMissingError,
    EnvResolveError,
    EnvTemplateError,
    MissingReference,
    Resolution,
    merge_layers,
    resolve_env,
)


class MergeLayersTest(unittest.TestCase):
    def test_later_layers_override_and_output_is_sorted(self) -> None:
        merged = merge_layers([{"B": "1", "A": "1"}, {"B": "2"}, {}])
        self.assertEqual(merged, {"A": "1", "B": "2"})
        self.assertEqual(list(merged), ["A", "B"])

    def test_empty_layers(self) -> None:
        self.assertEqual(merge_layers([]), {})
        self.assertEqual(merge_layers(()), {})

    def test_rejects_non_sequence_layers(self) -> None:
        for layers in ({"A": "1"}, "A=1", b"A=1", None, 3):
            with self.subTest(layers=layers), self.assertRaises(EnvResolveError):
                merge_layers(layers)  # type: ignore[arg-type]

    def test_rejects_non_mapping_layer(self) -> None:
        with self.assertRaisesRegex(EnvResolveError, "layer 1 must be a mapping"):
            merge_layers([{}, [("A", "1")]])  # type: ignore[list-item]

    def test_rejects_invalid_names(self) -> None:
        for name in ("", "1A", "A-B", "A B", "A\n", 7):
            with self.subTest(name=name), self.assertRaises(EnvResolveError):
                merge_layers([{name: "x"}])  # type: ignore[dict-item]

    def test_rejects_non_string_values(self) -> None:
        for value in (1, None, True, b"x"):
            with self.subTest(value=value), self.assertRaisesRegex(EnvResolveError, "must be a string"):
                merge_layers([{"A": value}])  # type: ignore[dict-item]


class ResolveEnvTest(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(resolve_env([]), Resolution(values={}, missing=()))

    def test_plain_values_pass_through(self) -> None:
        result = resolve_env([{"A": "hello", "B": ""}])
        self.assertEqual(result.values, {"A": "hello", "B": ""})
        self.assertEqual(result.missing, ())

    def test_references_across_layers(self) -> None:
        base = {"HOST": "localhost", "PORT": "5432", "URL": "db://${HOST}:${PORT}/app"}
        override = {"HOST": "db.internal"}
        result = resolve_env([base, override])
        self.assertEqual(result.values["URL"], "db://db.internal:5432/app")

    def test_chained_references(self) -> None:
        result = resolve_env([{"A": "${B}-a", "B": "${C}-b", "C": "c"}])
        self.assertEqual(result.values, {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_default_used_when_missing_or_empty(self) -> None:
        result = resolve_env([{"EMPTY": "", "A": "${UNSET:-x}", "B": "${EMPTY:-y}"}])
        self.assertEqual(result.values["A"], "x")
        self.assertEqual(result.values["B"], "y")
        self.assertEqual(result.missing, ())

    def test_default_ignored_when_set(self) -> None:
        result = resolve_env([{"SET": "v", "A": "${SET:-fallback}"}])
        self.assertEqual(result.values["A"], "v")

    def test_empty_default(self) -> None:
        self.assertEqual(resolve_env([{"A": "<${UNSET:-}>"}]).values["A"], "<>")

    def test_nested_default(self) -> None:
        layers = [{"B": "b", "A": "${X:-${Y:-${B}}}", "C": "${X:-pre-${B}-post}"}]
        result = resolve_env(layers)
        self.assertEqual(result.values["A"], "b")
        self.assertEqual(result.values["C"], "pre-b-post")

    def test_unused_default_is_not_expanded(self) -> None:
        result = resolve_env([{"SET": "v", "A": "${SET:-${MISSING}}"}])
        self.assertEqual(result.values["A"], "v")
        self.assertEqual(result.missing, ())

    def test_default_may_contain_colon_and_dash(self) -> None:
        self.assertEqual(resolve_env([{"A": "${X:-a:-b}"}]).values["A"], "a:-b")

    def test_dollar_escapes_and_literals(self) -> None:
        result = resolve_env([{"A": "$$HOME", "B": "cost $5", "C": "end$", "D": "$${A}"}])
        self.assertEqual(
            result.values, {"A": "$HOME", "B": "cost $5", "C": "end$", "D": "${A}"}
        )

    def test_braces_outside_references_are_literal(self) -> None:
        self.assertEqual(resolve_env([{"A": "{x}}"}]).values["A"], "{x}}")

    def test_values_are_sorted_by_name(self) -> None:
        result = resolve_env([{"Z": "1", "M": "${Z}", "A": "2"}])
        self.assertEqual(list(result.values), ["A", "M", "Z"])

    def test_resolution_is_frozen(self) -> None:
        result = resolve_env([])
        with self.assertRaises(AttributeError):
            result.missing = ()  # type: ignore[misc]


class CycleTest(unittest.TestCase):
    def test_self_reference(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_multi_step_cycle_is_reported_deterministically(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"C": "${A}", "B": "${C}", "A": "${B}", "D": "ok"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "C", "A"))
        self.assertIn("A -> B -> C -> A", str(ctx.exception))

    def test_cycle_through_taken_default(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "${X:-${B}}", "B": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_cycle_detected_when_default_given(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env([{"A": "${B:-x}", "B": "${A:-y}"}])

    def test_cycle_detected_in_non_strict_mode(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env([{"A": "${B}", "B": "${A}"}], strict=False)

    def test_layer_override_breaks_cycle(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${A}"}, {"B": "b"}])
        self.assertEqual(result.values, {"A": "b", "B": "b"})

    def test_diamond_is_not_a_cycle(self) -> None:
        result = resolve_env([{"A": "${B}${C}", "B": "${D}", "C": "${D}", "D": "d"}])
        self.assertEqual(result.values["A"], "dd")


class MissingTest(unittest.TestCase):
    LAYERS = [{"B": "${NOPE}", "A": "${NOPE}/${GONE}", "C": "${GONE:-ok}"}]

    def test_strict_raises_with_sorted_diagnostics(self) -> None:
        with self.assertRaises(EnvMissingError) as ctx:
            resolve_env(self.LAYERS)
        self.assertEqual(
            ctx.exception.missing,
            (
                MissingReference("GONE", ("A",)),
                MissingReference("NOPE", ("A", "B")),
            ),
        )
        self.assertEqual(
            str(ctx.exception),
            "missing variables: GONE (referenced by A); NOPE (referenced by A, B)",
        )

    def test_non_strict_reports_and_substitutes_empty(self) -> None:
        result = resolve_env(self.LAYERS, strict=False)
        self.assertEqual(result.values, {"A": "/", "B": "", "C": "ok"})
        self.assertEqual([ref.name for ref in result.missing], ["GONE", "NOPE"])

    def test_missing_inside_used_default_is_attributed_to_owner(self) -> None:
        result = resolve_env([{"A": "${X:-${Y}}"}], strict=False)
        self.assertEqual(result.missing, (MissingReference("Y", ("A",)),))

    def test_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(EnvMissingError, ValueError))
        self.assertTrue(issubclass(EnvCycleError, EnvResolveError))
        self.assertTrue(issubclass(EnvTemplateError, EnvResolveError))


class MalformedTemplateTest(unittest.TestCase):
    def test_malformed_templates(self) -> None:
        cases = {
            "${": "invalid reference",
            "${}": "invalid reference",
            "${1A}": "invalid reference",
            "${A": "unterminated",
            "${A:-x": "unterminated",
            "${A:-${B}": "unterminated",
            "${A-x}": "unexpected '-'",
            "${A:x}": "unexpected ':'",
            "${A B}": "unexpected ' '",
        }
        for template, message in cases.items():
            with self.subTest(template=template):
                with self.assertRaisesRegex(EnvTemplateError, message):
                    resolve_env([{"V": template}])

    def test_error_names_owning_variable(self) -> None:
        with self.assertRaisesRegex(EnvTemplateError, "'BAD'"):
            resolve_env([{"OK": "x", "BAD": "${"}])

    def test_malformed_template_in_overridden_value_is_ignored(self) -> None:
        result = resolve_env([{"A": "${"}, {"A": "fine"}])
        self.assertEqual(result.values, {"A": "fine"})


if __name__ == "__main__":
    unittest.main()
