import dataclasses
import unittest
from types import MappingProxyType

from repo_ready.d28f_env_resolve_046 import (
    EnvCycleError,
    EnvMissingError,
    EnvResolution,
    EnvResolveError,
    EnvTemplateError,
    MissingReference,
    resolve_env,
)


def values(*layers: dict) -> dict[str, str]:
    return resolve_env(list(layers)).as_dict()


class TestHappyPaths(unittest.TestCase):
    def test_plain_values_pass_through(self) -> None:
        self.assertEqual(values({"A": "one", "B": "two"}), {"A": "one", "B": "two"})

    def test_simple_reference(self) -> None:
        self.assertEqual(values({"HOST": "db", "URL": "pg://${HOST}/x"})["URL"], "pg://db/x")

    def test_chained_references(self) -> None:
        env = values({"A": "${B}-a", "B": "${C}-b", "C": "c"})
        self.assertEqual(env, {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_later_layers_override_earlier(self) -> None:
        base = {"HOST": "localhost", "PORT": "5432", "URL": "${HOST}:${PORT}"}
        override = {"HOST": "prod"}
        self.assertEqual(values(base, override)["URL"], "prod:5432")

    def test_override_can_reference_key_from_lower_layer(self) -> None:
        self.assertEqual(values({"A": "a"}, {"B": "${A}b"})["B"], "ab")

    def test_default_used_when_undefined(self) -> None:
        self.assertEqual(values({"X": "${MISSING:-fallback}"})["X"], "fallback")

    def test_default_used_when_empty(self) -> None:
        self.assertEqual(values({"E": "", "X": "${E:-fallback}"})["X"], "fallback")

    def test_default_ignored_when_set(self) -> None:
        self.assertEqual(values({"V": "set", "X": "${V:-fallback}"})["X"], "set")

    def test_empty_default(self) -> None:
        result = resolve_env([{"X": "[${MISSING:-}]"}])
        self.assertEqual(result.as_dict()["X"], "[]")
        self.assertTrue(result.ok)

    def test_nested_default_references(self) -> None:
        env = values({"B": "bee", "X": "${A:-${B}/${C:-sea}}"})
        self.assertEqual(env["X"], "bee/sea")

    def test_default_may_contain_special_characters(self) -> None:
        self.assertEqual(values({"X": "${A:-a:-b $ c-d}"})["X"], "a:-b $ c-d")

    def test_dollar_escape_and_lone_dollars(self) -> None:
        env = values({"A": "x", "X": "$${A} $A cost $5 $"})
        self.assertEqual(env["X"], "${A} $A cost $5 $")

    def test_escape_inside_default(self) -> None:
        self.assertEqual(values({"X": "${A:-$$}"})["X"], "$")

    def test_unused_default_is_not_evaluated(self) -> None:
        result = resolve_env([{"A": "a", "X": "${A:-${X}${NOPE}}"}])
        self.assertEqual(result.as_dict()["X"], "a")
        self.assertEqual(result.missing, ())

    def test_shared_dependency_resolved_once(self) -> None:
        env = values({"BASE": "b", "X": "${BASE}${BASE}", "Y": "${X}${BASE}"})
        self.assertEqual(env, {"BASE": "b", "X": "bb", "Y": "bbb"})

    def test_accepts_tuple_and_mapping_proxy(self) -> None:
        result = resolve_env((MappingProxyType({"A": "1"}), {"B": "${A}"}))
        self.assertEqual(result.as_dict(), {"A": "1", "B": "1"})


class TestEdgeCases(unittest.TestCase):
    def test_no_layers(self) -> None:
        self.assertEqual(resolve_env([]), EnvResolution((), ()))

    def test_empty_layers(self) -> None:
        self.assertEqual(resolve_env([{}, {}]), EnvResolution((), ()))

    def test_empty_value(self) -> None:
        self.assertEqual(resolve_env([{"A": ""}]).values, (("A", ""),))

    def test_empty_override_replaces_value(self) -> None:
        self.assertEqual(values({"A": "x"}, {"A": ""}), {"A": ""})

    def test_single_character_names(self) -> None:
        self.assertEqual(values({"_": "u", "a": "${_}"})["a"], "u")

    def test_values_sorted_by_key(self) -> None:
        result = resolve_env([{"b": "2", "C": "3"}, {"a": "1", "B": "4"}])
        self.assertEqual([k for k, _ in result.values], ["B", "C", "a", "b"])

    def test_deterministic_results(self) -> None:
        layers = [{"Z": "${Y}${Q}", "Y": "${P}", "A": "${Q}"}]
        first = resolve_env(layers)
        self.assertEqual(first, resolve_env(layers))
        self.assertEqual(first, resolve_env([dict(reversed(list(layers[0].items())))]))

    def test_long_chain(self) -> None:
        layer = {f"K{i}": f"${{K{i + 1}}}" for i in range(200)}
        layer["K200"] = "end"
        self.assertEqual(values(layer)["K0"], "end")

    def test_inputs_are_not_mutated(self) -> None:
        layer = {"A": "${B:-b}"}
        resolve_env([layer])
        self.assertEqual(layer, {"A": "${B:-b}"})

    def test_result_is_frozen(self) -> None:
        result = resolve_env([])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.missing = ()  # type: ignore[misc]


class TestMissing(unittest.TestCase):
    def test_missing_reference_reported_and_blank(self) -> None:
        result = resolve_env([{"X": "a${NOPE}b"}])
        self.assertEqual(result.as_dict(), {"X": "ab"})
        self.assertEqual(result.missing, (MissingReference("X", "NOPE"),))
        self.assertFalse(result.ok)

    def test_missing_sorted_and_deduplicated(self) -> None:
        result = resolve_env([{"Y": "${B}${A}${B}", "X": "${B}"}])
        self.assertEqual(
            result.missing,
            (
                MissingReference("X", "B"),
                MissingReference("Y", "A"),
                MissingReference("Y", "B"),
            ),
        )

    def test_missing_reported_against_owning_key(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${GONE}"}])
        self.assertEqual(result.missing, (MissingReference("B", "GONE"),))

    def test_missing_inside_taken_default(self) -> None:
        result = resolve_env([{"X": "${A:-${B}}"}])
        self.assertEqual(result.missing, (MissingReference("X", "B"),))

    def test_strict_raises_with_all_missing(self) -> None:
        with self.assertRaises(EnvMissingError) as ctx:
            resolve_env([{"X": "${A}", "Y": "${B}"}], strict=True)
        self.assertEqual(
            ctx.exception.missing,
            (MissingReference("X", "A"), MissingReference("Y", "B")),
        )
        self.assertEqual(str(ctx.exception), "undefined references: X -> A, Y -> B")
        self.assertIsInstance(ctx.exception, ValueError)

    def test_strict_passes_when_complete(self) -> None:
        result = resolve_env([{"A": "1", "B": "${A}${C:-}"}], strict=True)
        self.assertEqual(result.as_dict(), {"A": "1", "B": "1"})


class TestCycles(unittest.TestCase):
    def assert_cycle(self, layer: dict, cycle: tuple[str, ...]) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([layer])
        self.assertEqual(ctx.exception.cycle, cycle)
        self.assertEqual(str(ctx.exception), "reference cycle: " + " -> ".join(cycle))
        self.assertIsInstance(ctx.exception, EnvResolveError)

    def test_self_reference(self) -> None:
        self.assert_cycle({"A": "${A}"}, ("A", "A"))

    def test_two_key_cycle(self) -> None:
        self.assert_cycle({"A": "${B}", "B": "${A}"}, ("A", "B", "A"))

    def test_cycle_reported_from_first_entry_point(self) -> None:
        self.assert_cycle({"A": "${B}", "B": "${C}", "C": "${B}"}, ("B", "C", "B"))

    def test_cycle_through_taken_default(self) -> None:
        self.assert_cycle({"A": "${NOPE:-${B}}", "B": "${A}"}, ("A", "B", "A"))

    def test_cycle_even_when_default_present(self) -> None:
        self.assert_cycle({"A": "${B:-x}", "B": "${A:-y}"}, ("A", "B", "A"))

    def test_cycle_message_excludes_values(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "hunter2${A}"}])
        self.assertNotIn("hunter2", str(ctx.exception))


class TestMalformedTemplates(unittest.TestCase):
    def assert_template_error(self, value: str, offset: int, reason: str) -> None:
        with self.assertRaises(EnvTemplateError) as ctx:
            resolve_env([{"KEY": value}])
        self.assertEqual((ctx.exception.key, ctx.exception.offset), ("KEY", offset))
        self.assertEqual(ctx.exception.reason, reason)
        self.assertEqual(str(ctx.exception), f"KEY: {reason} at offset {offset}")

    def test_unterminated_reference(self) -> None:
        self.assert_template_error("ab${NAME", 2, "unterminated reference")

    def test_unterminated_default(self) -> None:
        self.assert_template_error("${A:-oops", 9, "unterminated reference")

    def test_empty_name(self) -> None:
        self.assert_template_error("x${}", 1, "invalid variable name")

    def test_name_starting_with_digit(self) -> None:
        self.assert_template_error("${1A}", 0, "invalid variable name")

    def test_bare_opening(self) -> None:
        self.assert_template_error("${", 0, "invalid variable name")

    def test_unsupported_operator(self) -> None:
        self.assert_template_error("${A:=b}", 3, "expected '}' or ':-'")

    def test_invalid_nested_reference(self) -> None:
        self.assert_template_error("${A:-${-}}", 5, "invalid variable name")

    def test_message_excludes_values(self) -> None:
        with self.assertRaises(EnvTemplateError) as ctx:
            resolve_env([{"KEY": "hunter2${"}])
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_first_malformed_key_in_sorted_order_reported(self) -> None:
        with self.assertRaises(EnvTemplateError) as ctx:
            resolve_env([{"Z": "${", "B": "${"}])
        self.assertEqual(ctx.exception.key, "B")


class TestInvalidInputs(unittest.TestCase):
    def test_layers_must_be_sequence(self) -> None:
        for bad in (None, {"A": "1"}, "A=1", b"A=1", 5, {"A"}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env(bad)  # type: ignore[arg-type]

    def test_layer_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(TypeError, "^layer 1 must be a mapping$"):
            resolve_env([{}, [("A", "1")]])  # type: ignore[list-item]

    def test_non_string_key(self) -> None:
        with self.assertRaisesRegex(TypeError, "^layer 0 has a non-string key$"):
            resolve_env([{1: "x"}])  # type: ignore[dict-item]

    def test_non_string_value(self) -> None:
        for bad in (None, 1, b"x", ["x"]):
            with self.subTest(bad=bad), self.assertRaisesRegex(
                TypeError, "^layer 0 value for A must be a string$"
            ):
                resolve_env([{"A": bad}])  # type: ignore[dict-item]

    def test_invalid_key_names(self) -> None:
        for bad in ("", "1A", "A-B", "A B", "A=", "É"):
            with self.subTest(bad=bad), self.assertRaises(EnvResolveError):
                resolve_env([{bad: "x"}])


if __name__ == "__main__":
    unittest.main()
