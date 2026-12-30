import unittest
from types import MappingProxyType

from repo_ready.d30a_env_resolve_236 import (
    MAX_DEPTH,
    EnvCycleError,
    EnvResolveError,
    MissingKeyError,
    MissingReference,
    ResolvedEnv,
    resolve_env,
)


class TestHappyPath(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        empty = ResolvedEnv(values={}, origins={}, missing=())
        self.assertEqual(resolve_env([]), empty)
        self.assertEqual(resolve_env(()), empty)
        self.assertEqual(resolve_env([{}, {}]), empty)

    def test_plain_values_and_empty_string(self) -> None:
        result = resolve_env([{"A": "1", "B": ""}])
        self.assertEqual(result.values, {"A": "1", "B": ""})
        self.assertEqual(result.missing, ())

    def test_later_layer_wins_and_origins_recorded(self) -> None:
        result = resolve_env([{"HOST": "localhost", "PORT": "80"}, {"PORT": "8080"}])
        self.assertEqual(result.values, {"HOST": "localhost", "PORT": "8080"})
        self.assertEqual(result.origins, {"HOST": 0, "PORT": 1})

    def test_references_resolve_across_layers(self) -> None:
        result = resolve_env(
            [
                {"URL": "http://${HOST}:${PORT}/", "HOST": "example"},
                {"PORT": "9000"},
            ]
        )
        self.assertEqual(result.values["URL"], "http://example:9000/")

    def test_override_applies_before_expansion(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "base"}, {"B": "override"}])
        self.assertEqual(result.values["A"], "override")

    def test_transitive_chain(self) -> None:
        result = resolve_env([{"A": "${B}-a", "B": "${C}-b", "C": "c"}])
        self.assertEqual(result.values, {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_default_used_when_undefined_or_empty(self) -> None:
        result = resolve_env([{"A": "${X:-fallback}", "B": "${E:-fallback}", "E": ""}])
        self.assertEqual(result.values["A"], "fallback")
        self.assertEqual(result.values["B"], "fallback")
        self.assertEqual(result.missing, ())

    def test_default_ignored_when_defined(self) -> None:
        result = resolve_env([{"A": "${B:-fallback}", "B": "set"}])
        self.assertEqual(result.values["A"], "set")

    def test_empty_default(self) -> None:
        self.assertEqual(resolve_env([{"A": "x${U:-}y"}]).values["A"], "xy")

    def test_nested_default_templates(self) -> None:
        result = resolve_env([{"A": "${X:-${Y:-${Z}}}", "Z": "deep"}])
        self.assertEqual(result.values["A"], "deep")

    def test_unused_default_is_not_evaluated(self) -> None:
        result = resolve_env([{"A": "${B:-${MISSING}}", "B": "ok"}])
        self.assertEqual(result.values["A"], "ok")
        self.assertEqual(result.missing, ())

    def test_dollar_escape_and_literal_braces(self) -> None:
        result = resolve_env([{"A": "$$HOME costs $$5 {x} }"}])
        self.assertEqual(result.values["A"], "$HOME costs $5 {x} }")

    def test_escaped_dollar_in_default(self) -> None:
        self.assertEqual(resolve_env([{"A": "${X:-$$1}"}]).values["A"], "$1")

    def test_output_sorted_regardless_of_input_order(self) -> None:
        result = resolve_env([{"Z": "1", "A": "2"}, {"M": "3"}])
        self.assertEqual(list(result.values), ["A", "M", "Z"])
        self.assertEqual(list(result.origins), ["A", "M", "Z"])

    def test_accepts_any_mapping_layer(self) -> None:
        self.assertEqual(resolve_env([MappingProxyType({"A": "1"})]).values, {"A": "1"})

    def test_is_deterministic(self) -> None:
        layers = [{"B": "${A}", "A": "${MISSING}", "C": "${OTHER}"}]
        self.assertEqual(resolve_env(layers), resolve_env(layers))

    def test_does_not_mutate_input(self) -> None:
        layer = {"A": "${B}", "B": "1"}
        resolve_env([layer])
        self.assertEqual(layer, {"A": "${B}", "B": "1"})


class TestMissingKeys(unittest.TestCase):
    def test_missing_reported_and_expands_empty(self) -> None:
        result = resolve_env([{"A": "x${NOPE}y"}])
        self.assertEqual(result.values["A"], "xy")
        self.assertEqual(result.missing, (MissingReference("NOPE", "A"),))

    def test_missing_sorted_and_deduplicated(self) -> None:
        result = resolve_env([{"B": "${Z}${Y}${Z}", "A": "${Z}"}])
        self.assertEqual(
            result.missing,
            (
                MissingReference("Y", "B"),
                MissingReference("Z", "A"),
                MissingReference("Z", "B"),
            ),
        )

    def test_missing_inside_used_default_attributed_to_owner(self) -> None:
        result = resolve_env([{"A": "${X:-${Y}}"}])
        self.assertEqual(result.missing, (MissingReference("Y", "A"),))

    def test_defined_empty_is_not_missing(self) -> None:
        self.assertEqual(resolve_env([{"A": "${E}", "E": ""}]).missing, ())

    def test_strict_raises_with_details(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_env([{"A": "${NOPE}"}], strict=True)
        self.assertEqual(ctx.exception.missing, (MissingReference("NOPE", "A"),))
        self.assertIn("NOPE (referenced by A)", str(ctx.exception))
        self.assertIsInstance(ctx.exception, EnvResolveError)

    def test_strict_passes_when_complete(self) -> None:
        self.assertEqual(resolve_env([{"A": "${B:-x}"}], strict=True).values["A"], "x")


class TestCycles(unittest.TestCase):
    def test_self_reference(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_multi_step_cycle_path(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"C": "${A}", "B": "${C}", "A": "${B}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "C", "A"))
        self.assertEqual(str(ctx.exception), "reference cycle: A -> B -> C -> A")

    def test_cycle_through_default(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env([{"A": "${X:-${B}}", "B": "${A}"}])

    def test_cycle_inside_used_reference_with_default(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env([{"A": "${B:-x}", "B": "${A}"}])

    def test_override_can_break_cycle(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${A}"}, {"B": "done"}])
        self.assertEqual(result.values, {"A": "done", "B": "done"})

    def test_diamond_is_not_a_cycle(self) -> None:
        result = resolve_env([{"A": "${B}${C}", "B": "${D}", "C": "${D}", "D": "d"}])
        self.assertEqual(result.values["A"], "dd")


class TestBoundaries(unittest.TestCase):
    def test_chain_at_max_depth(self) -> None:
        layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(MAX_DEPTH - 1)}
        layer[f"V{MAX_DEPTH - 1}"] = "end"
        self.assertEqual(resolve_env([layer]).values["V0"], "end")

    def test_chain_beyond_max_depth(self) -> None:
        layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(MAX_DEPTH)}
        layer[f"V{MAX_DEPTH}"] = "end"
        with self.assertRaises(EnvResolveError):
            resolve_env([layer])

    def test_default_nesting_at_and_beyond_max_depth(self) -> None:
        def nested(levels: int) -> str:
            return "${X:-" * levels + "v" + "}" * levels

        self.assertEqual(resolve_env([{"A": nested(MAX_DEPTH)}]).values["A"], "v")
        with self.assertRaises(EnvResolveError):
            resolve_env([{"A": nested(MAX_DEPTH + 1)}])

    def test_single_character_and_underscore_names(self) -> None:
        result = resolve_env([{"_": "u", "a": "${_}", "_9": "${a}"}])
        self.assertEqual(result.values, {"_": "u", "_9": "u", "a": "u"})


class TestInvalidInput(unittest.TestCase):
    def test_rejects_non_sequence_layers(self) -> None:
        for layers in (None, {"A": "1"}, "A=1", {("A", "1")}, 3):
            with self.subTest(layers=layers), self.assertRaises(EnvResolveError):
                resolve_env(layers)

    def test_rejects_non_mapping_layer(self) -> None:
        for layer in (None, [("A", "1")], "A=1", 1):
            with self.subTest(layer=layer), self.assertRaises(EnvResolveError):
                resolve_env([{}, layer])

    def test_rejects_invalid_names(self) -> None:
        for name in ("", "1A", "A-B", "A B", "A\n", " A", "Ä", "A.B", 1, None, b"A"):
            with self.subTest(name=name), self.assertRaises(EnvResolveError):
                resolve_env([{name: "x"}])

    def test_rejects_non_string_values(self) -> None:
        for value in (None, 1, True, b"x", ["x"]):
            with self.subTest(value=value), self.assertRaises(EnvResolveError):
                resolve_env([{"A": value}])

    def test_rejects_nul_in_value(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"A": "a\x00b"}])

    def test_rejects_malformed_templates(self) -> None:
        bad = [
            "$",
            "a$",
            "$HOME",
            "${",
            "${A",
            "${}",
            "${1A}",
            "${A B}",
            "${A-x}",
            "${A:x}",
            "${A:=x}",
            "${A:-x",
            "${A:-${B}",
            "${A\n}",
            "${X:-$}",
            "${X:-$Y}",
        ]
        for template in bad:
            with self.subTest(template=template), self.assertRaises(EnvResolveError):
                resolve_env([{"T": template}])

    def test_malformed_template_error_names_key(self) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env([{"GOOD": "ok", "BAD": "${"}])
        self.assertTrue(str(ctx.exception).startswith("BAD: "))

    def test_malformed_template_in_overridden_layer_is_ignored(self) -> None:
        self.assertEqual(resolve_env([{"A": "${"}, {"A": "ok"}]).values, {"A": "ok"})

    def test_rejects_non_bool_strict(self) -> None:
        for strict in (1, "yes", None):
            with self.subTest(strict=strict), self.assertRaises(EnvResolveError):
                resolve_env([], strict=strict)


if __name__ == "__main__":
    unittest.main()
