import dataclasses
import unittest

from repo_ready.d30a_env_resolve_106 import (
    EnvCycleError,
    EnvLayer,
    EnvResolution,
    EnvResolveError,
    MissingReference,
    MissingVariableError,
    TemplateSyntaxError,
    resolve_env,
)


def resolve(*layers: dict[str, str], strict: bool = False) -> EnvResolution:
    return resolve_env(
        [EnvLayer(f"layer{i}", values) for i, values in enumerate(layers)], strict=strict
    )


class TestHappyPaths(unittest.TestCase):
    def test_plain_values(self) -> None:
        result = resolve({"B": "2", "A": "1"})
        self.assertEqual(result.values, {"A": "1", "B": "2"})
        self.assertEqual(list(result.values), ["A", "B"])
        self.assertTrue(result.ok)
        self.assertEqual((result.missing, result.unresolved), ((), ()))

    def test_reference_chain(self) -> None:
        result = resolve({"HOST": "db", "PORT": "5432", "URL": "pg://${HOST}:${PORT}/x"})
        self.assertEqual(result.values["URL"], "pg://db:5432/x")

    def test_transitive_references(self) -> None:
        result = resolve({"A": "${B}-a", "B": "${C}-b", "C": "c"})
        self.assertEqual(result.values, {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_later_layer_overrides_and_sources(self) -> None:
        result = resolve(
            {"HOST": "localhost", "URL": "http://${HOST}"},
            {"HOST": "prod.example"},
        )
        self.assertEqual(result.values["URL"], "http://prod.example")
        self.assertEqual(result.sources, {"HOST": "layer1", "URL": "layer0"})

    def test_later_layer_can_reference_earlier_keys(self) -> None:
        result = resolve({"BASE": "/srv"}, {"DATA": "${BASE}/data"})
        self.assertEqual(result.values["DATA"], "/srv/data")

    def test_default_used_when_undefined(self) -> None:
        result = resolve({"A": "${MISSING:-fallback}"})
        self.assertEqual(result.values, {"A": "fallback"})
        self.assertTrue(result.ok)

    def test_default_used_when_empty(self) -> None:
        result = resolve({"EMPTY": "", "A": "${EMPTY:-fallback}", "B": "[${EMPTY}]"})
        self.assertEqual(result.values["A"], "fallback")
        self.assertEqual(result.values["B"], "[]")

    def test_default_ignored_when_set(self) -> None:
        self.assertEqual(resolve({"X": "set", "A": "${X:-other}"}).values["A"], "set")

    def test_empty_default(self) -> None:
        self.assertEqual(resolve({"A": "<${NOPE:-}>"}).values["A"], "<>")

    def test_nested_default_references(self) -> None:
        result = resolve({"B": "bee", "A": "${X:-${Y:-${B}}}!"})
        self.assertEqual(result.values["A"], "bee!")

    def test_dollar_escape_and_plain_braces(self) -> None:
        result = resolve({"A": "cost $$5 {ok} }", "B": "$${A}"})
        self.assertEqual(result.values, {"A": "cost $5 {ok} }", "B": "${A}"})

    def test_unicode_and_multiline_values(self) -> None:
        result = resolve({"A": "héllo\nwörld", "B": "${A}✓"})
        self.assertEqual(result.values["B"], "héllo\nwörld✓")

    def test_long_chain(self) -> None:
        layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(200)}
        layer["V200"] = "end"
        self.assertEqual(resolve(layer).values["V0"], "end")


class TestEmptyInputs(unittest.TestCase):
    def test_no_layers(self) -> None:
        self.assertEqual(resolve_env([]), EnvResolution({}, {}, (), ()))

    def test_empty_layer(self) -> None:
        self.assertEqual(resolve({}).values, {})

    def test_layer_values_default_to_empty(self) -> None:
        self.assertEqual(EnvLayer("base").values, {})

    def test_empty_value(self) -> None:
        self.assertEqual(resolve({"A": ""}).values, {"A": ""})


class TestMissing(unittest.TestCase):
    def test_missing_reference_is_reported(self) -> None:
        result = resolve({"A": "${NOPE}", "B": "ok"})
        self.assertFalse(result.ok)
        self.assertEqual(result.missing, (MissingReference("NOPE", "A"),))
        self.assertEqual(result.unresolved, ("A",))
        self.assertEqual(result.values, {"B": "ok"})
        self.assertEqual(result.sources, {"A": "layer0", "B": "layer0"})

    def test_missing_propagates_to_dependents(self) -> None:
        result = resolve({"A": "${B}", "B": "${C}", "D": "${B:-unused}"})
        self.assertEqual(result.missing, (MissingReference("C", "B"),))
        self.assertEqual(result.unresolved, ("A", "B", "D"))
        self.assertEqual(result.values, {})

    def test_all_missing_references_collected_sorted(self) -> None:
        result = resolve({"Z": "${Q}${P}${Q}", "A": "${R}"})
        self.assertEqual(
            result.missing,
            (
                MissingReference("R", "A"),
                MissingReference("P", "Z"),
                MissingReference("Q", "Z"),
            ),
        )

    def test_missing_inside_default(self) -> None:
        result = resolve({"A": "${X:-${Y}}"})
        self.assertEqual(result.missing, (MissingReference("Y", "A"),))

    def test_strict_raises(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve({"A": "${NOPE}"}, strict=True)
        self.assertEqual(ctx.exception.missing, (MissingReference("NOPE", "A"),))
        self.assertEqual(str(ctx.exception), "undefined variable(s): NOPE (referenced by A)")
        self.assertIsInstance(ctx.exception, ValueError)

    def test_strict_passes_when_complete(self) -> None:
        self.assertEqual(resolve({"A": "${B:-x}"}, strict=True).values, {"A": "x"})


class TestCycles(unittest.TestCase):
    def test_self_reference(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve({"A": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_self_reference_with_default_still_cycles(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve({"A": "${A:-x}"})

    def test_multi_key_cycle_is_deterministic(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve({"C": "${A}", "B": "${C}", "A": "${B}", "D": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "B", "C", "A"))
        self.assertEqual(str(ctx.exception), "reference cycle: A -> B -> C -> A")

    def test_cycle_through_taken_default(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve({"A": "${X:-${B}}", "B": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_untaken_default_does_not_cycle(self) -> None:
        result = resolve({"X": "x", "A": "${X:-${A}}"})
        self.assertEqual(result.values["A"], "x")

    def test_override_breaks_cycle(self) -> None:
        result = resolve({"A": "${B}", "B": "${A}"}, {"B": "b"})
        self.assertEqual(result.values, {"A": "b", "B": "b"})


class TestTemplateSyntax(unittest.TestCase):
    def assert_syntax(self, template: str, position: int, reason: str) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            resolve({"KEY": template})
        self.assertEqual((ctx.exception.position, ctx.exception.reason), (position, reason))
        self.assertEqual(ctx.exception.layer, "layer0")
        self.assertEqual(ctx.exception.key, "KEY")
        self.assertIsInstance(ctx.exception, EnvResolveError)

    def test_bare_dollar(self) -> None:
        self.assert_syntax("$HOME", 0, "'$' must be followed by '{' or '$'")
        self.assert_syntax("cost $", 5, "'$' must be followed by '{' or '$'")

    def test_empty_name(self) -> None:
        self.assert_syntax("${}", 2, "expected a variable name")

    def test_invalid_name_start(self) -> None:
        self.assert_syntax("${1A}", 2, "expected a variable name")
        self.assert_syntax("${:-x}", 2, "expected a variable name")

    def test_invalid_name_character(self) -> None:
        self.assert_syntax("${A-B}", 3, "expected '}' or ':-'")
        self.assert_syntax("${A B}", 3, "expected '}' or ':-'")
        self.assert_syntax("${A:=x}", 3, "expected '}' or ':-'")

    def test_unterminated_reference(self) -> None:
        self.assert_syntax("${A", 0, "unterminated '${'")
        self.assert_syntax("x${", 3, "expected a variable name")

    def test_unterminated_default(self) -> None:
        self.assert_syntax("${A:-x", 5, "unterminated default")
        self.assert_syntax("${A:-${B}", 5, "unterminated default")

    def test_malformed_nested_default(self) -> None:
        self.assert_syntax("${A:-$x}", 5, "'$' must be followed by '{' or '$'")

    def test_unused_template_still_validated(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve({"A": "${B:-$bad}", "B": "set"})

    def test_overridden_template_still_validated(self) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            resolve({"A": "${"}, {"A": "fine"})
        self.assertEqual(ctx.exception.layer, "layer0")


class TestValidation(unittest.TestCase):
    def test_invalid_layer_names(self) -> None:
        for name in ("", "   ", None, 3):
            with self.subTest(name=name), self.assertRaises(EnvResolveError):
                EnvLayer(name, {})  # type: ignore[arg-type]

    def test_values_must_be_mapping(self) -> None:
        for values in ([("A", "1")], "A=1", None):
            with self.subTest(values=values), self.assertRaises(EnvResolveError):
                EnvLayer("base", values)  # type: ignore[arg-type]

    def test_invalid_keys(self) -> None:
        for key in ("", "1A", "A-B", "A B", "A\n", " A", "Ä", 5, None):
            with self.subTest(key=key), self.assertRaises(EnvResolveError):
                EnvLayer("base", {key: "x"})  # type: ignore[dict-item]

    def test_valid_key_shapes(self) -> None:
        layer = EnvLayer("base", {"_": "1", "a1": "2", "A_B_9": "3"})
        self.assertEqual(list(layer.values), ["A_B_9", "_", "a1"])

    def test_invalid_values(self) -> None:
        for value in (None, 1, b"x", ["x"], "a\x00b"):
            with self.subTest(value=value), self.assertRaises(EnvResolveError):
                EnvLayer("base", {"A": value})  # type: ignore[dict-item]

    def test_layers_must_be_sequence_of_layers(self) -> None:
        for layers in ("abc", b"abc", None, {"A": "1"}, [{"A": "1"}], [EnvLayer("a"), "b"]):
            with self.subTest(layers=layers), self.assertRaises(EnvResolveError):
                resolve_env(layers)  # type: ignore[arg-type]

    def test_duplicate_layer_names(self) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env([EnvLayer("base"), EnvLayer("base")])
        self.assertEqual(str(ctx.exception), "duplicate layer name 'base'")

    def test_layer_copies_input(self) -> None:
        source = {"A": "1"}
        layer = EnvLayer("base", source)
        source["A"] = "changed"
        self.assertEqual(layer.values, {"A": "1"})


class TestDeterminism(unittest.TestCase):
    def test_insertion_order_does_not_matter(self) -> None:
        forward = resolve({"A": "${C}", "B": "${NOPE}", "C": "c"})
        backward = resolve({"C": "c", "B": "${NOPE}", "A": "${C}"})
        self.assertEqual(forward, backward)
        self.assertEqual(list(forward.sources), ["A", "B", "C"])

    def test_repeated_calls_equal(self) -> None:
        layers = [EnvLayer("base", {"A": "${B:-x}", "C": "${D}"}), EnvLayer("env", {"B": "b"})]
        self.assertEqual(resolve_env(layers), resolve_env(tuple(layers)))

    def test_result_is_frozen(self) -> None:
        result = resolve({})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.missing = ()  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
