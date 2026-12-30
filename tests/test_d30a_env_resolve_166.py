import dataclasses
import unittest
from types import MappingProxyType

from repo_ready.d30a_env_resolve_166 import (
    MAX_DEPTH,
    EnvResolveError,
    MissingKey,
    ResolveResult,
    resolve_env,
)


def resolve(*layers: dict, strict: bool = False) -> dict[str, str]:
    return resolve_env(list(layers), strict=strict).as_dict()


class TestHappyPaths(unittest.TestCase):
    def test_plain_values(self) -> None:
        self.assertEqual(resolve({"A": "1", "B": "two"}), {"A": "1", "B": "two"})

    def test_reference(self) -> None:
        env = resolve({"HOST": "db", "URL": "pg://${HOST}:5432"})
        self.assertEqual(env["URL"], "pg://db:5432")

    def test_chained_references(self) -> None:
        env = resolve({"A": "${B}-a", "B": "${C}-b", "C": "c"})
        self.assertEqual(env, {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_later_layer_overrides(self) -> None:
        env = resolve({"HOST": "db", "URL": "${HOST}"}, {"HOST": "prod"})
        self.assertEqual(env, {"HOST": "prod", "URL": "prod"})

    def test_default_used_when_unset(self) -> None:
        result = resolve_env([{"PORT": "${P:-8080}"}])
        self.assertEqual(result.as_dict(), {"PORT": "8080"})
        self.assertTrue(result.ok)

    def test_default_used_when_empty(self) -> None:
        self.assertEqual(resolve({"P": "", "PORT": "${P:-8080}"})["PORT"], "8080")

    def test_default_ignored_when_set(self) -> None:
        self.assertEqual(resolve({"P": "9", "PORT": "${P:-8080}"})["PORT"], "9")

    def test_empty_default(self) -> None:
        self.assertEqual(resolve({"X": "a${Y:-}b"})["X"], "ab")

    def test_nested_default(self) -> None:
        env = resolve({"B": "bee", "X": "${A:-${B:-z}}", "Y": "${A:-${C:-z}}"})
        self.assertEqual((env["X"], env["Y"]), ("bee", "z"))

    def test_default_with_colon_and_dash(self) -> None:
        self.assertEqual(resolve({"X": "${A:-a:-b-c}"})["X"], "a:-b-c")

    def test_escaped_dollar(self) -> None:
        self.assertEqual(resolve({"X": "cost $$5 $${A}"})["X"], "cost $5 ${A}")

    def test_top_level_closing_brace_is_literal(self) -> None:
        self.assertEqual(resolve({"X": "{}"})["X"], "{}")

    def test_reference_to_empty_value_without_default(self) -> None:
        result = resolve_env([{"E": "", "X": "<${E}>"}])
        self.assertEqual(result.as_dict()["X"], "<>")
        self.assertEqual(result.missing, ())

    def test_accepts_tuple_and_mapping_proxy(self) -> None:
        result = resolve_env((MappingProxyType({"A": "1"}),))
        self.assertEqual(result.values, (("A", "1"),))


class TestEdgeCases(unittest.TestCase):
    def test_no_layers(self) -> None:
        self.assertEqual(resolve_env([]), ResolveResult((), ()))

    def test_empty_layers(self) -> None:
        self.assertEqual(resolve_env([{}, {}]), ResolveResult((), ()))

    def test_empty_value(self) -> None:
        self.assertEqual(resolve({"A": ""}), {"A": ""})

    def test_values_sorted_by_name(self) -> None:
        result = resolve_env([{"b": "1", "A": "2"}, {"_z": "3", "a": "4"}])
        self.assertEqual([name for name, _ in result.values], ["A", "_z", "a", "b"])

    def test_deterministic_across_insertion_order(self) -> None:
        first = resolve_env([{"A": "${M}", "B": "${M}${N}", "C": "${B}"}])
        second = resolve_env([{"C": "${B}", "B": "${M}${N}", "A": "${M}"}])
        self.assertEqual(first, second)

    def test_result_is_frozen(self) -> None:
        result = resolve_env([])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.values = ()  # type: ignore[misc]

    def test_overridden_value_not_resolved_for_missing(self) -> None:
        result = resolve_env([{"A": "${GONE}"}, {"A": "ok"}])
        self.assertEqual(result, ResolveResult((("A", "ok"),), ()))

    def test_unused_default_reference_not_reported(self) -> None:
        result = resolve_env([{"A": "1", "X": "${A:-${GONE}}"}])
        self.assertEqual(result.missing, ())

    def test_chain_at_max_depth(self) -> None:
        layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(MAX_DEPTH - 1)}
        layer[f"V{MAX_DEPTH - 1}"] = "end"
        self.assertEqual(resolve(layer)["V0"], "end")

    def test_chain_beyond_max_depth(self) -> None:
        layer = {f"V{i:03d}": f"${{V{i + 1:03d}}}" for i in range(MAX_DEPTH)}
        layer[f"V{MAX_DEPTH:03d}"] = "end"
        with self.assertRaisesRegex(EnvResolveError, "deeper than"):
            resolve_env([layer])

    def test_default_nesting_at_and_beyond_max_depth(self) -> None:
        def nested(depth: int) -> str:
            return "${A:-" * depth + "x" + "}" * depth

        self.assertEqual(resolve({"X": nested(MAX_DEPTH)})["X"], "x")
        with self.assertRaisesRegex(EnvResolveError, "nested deeper"):
            resolve_env([{"X": nested(MAX_DEPTH + 1)}])


class TestMissingKeys(unittest.TestCase):
    def test_missing_reported_and_expanded_empty(self) -> None:
        result = resolve_env([{"URL": "http://${HOST}/", "B": "${HOST}${PORT}"}])
        self.assertFalse(result.ok)
        self.assertEqual(result.as_dict(), {"B": "", "URL": "http:///"})
        self.assertEqual(
            result.missing,
            (MissingKey("HOST", ("B", "URL")), MissingKey("PORT", ("B",))),
        )

    def test_missing_inside_default(self) -> None:
        result = resolve_env([{"X": "${A:-${B}}"}])
        self.assertEqual(result.missing, (MissingKey("B", ("X",)),))

    def test_missing_attributed_to_defining_key(self) -> None:
        result = resolve_env([{"X": "${Y}", "Y": "${Z}"}])
        self.assertEqual(result.missing, (MissingKey("Z", ("Y",)),))

    def test_strict_raises_with_diagnostics(self) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env([{"B": "${HOST}${PORT}", "A": "${HOST}"}], strict=True)
        self.assertEqual(
            str(ctx.exception),
            "missing keys: HOST (referenced by A, B); PORT (referenced by B)",
        )

    def test_strict_passes_when_complete(self) -> None:
        self.assertEqual(resolve({"A": "${B:-x}"}, strict=True), {"A": "x"})


class TestCycles(unittest.TestCase):
    def assert_cycle(self, layer: dict, message: str) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env([layer])
        self.assertEqual(str(ctx.exception), message)

    def test_self_reference(self) -> None:
        self.assert_cycle({"A": "${A}"}, "cycle detected: A -> A")

    def test_self_reference_with_default(self) -> None:
        self.assert_cycle({"A": "${A:-x}"}, "cycle detected: A -> A")

    def test_two_node_cycle(self) -> None:
        self.assert_cycle({"B": "${A}", "A": "${B}"}, "cycle detected: A -> B -> A")

    def test_cycle_reached_from_outside(self) -> None:
        self.assert_cycle(
            {"A": "${B}", "B": "${C}", "C": "${D:-${B}}"},
            "cycle detected: B -> C -> B",
        )

    def test_cycle_through_default(self) -> None:
        self.assert_cycle({"A": "${X:-${B}}", "B": "${A}"}, "cycle detected: A -> B -> A")

    def test_cycle_created_by_override(self) -> None:
        with self.assertRaisesRegex(EnvResolveError, "cycle detected: A -> B -> A"):
            resolve_env([{"A": "${B}", "B": "b"}, {"B": "${A}"}])

    def test_diamond_is_not_a_cycle(self) -> None:
        env = resolve({"A": "${B}${C}", "B": "${D}", "C": "${D}", "D": "d"})
        self.assertEqual(env["A"], "dd")


class TestInvalidInput(unittest.TestCase):
    def assert_invalid(self, layers: object, pattern: str, **kwargs: object) -> None:
        with self.assertRaisesRegex(EnvResolveError, pattern):
            resolve_env(layers, **kwargs)  # type: ignore[arg-type]

    def test_layers_type(self) -> None:
        for bad in (None, "A=1", b"A", {"A": "1"}, iter([{}])):
            with self.subTest(bad=bad):
                self.assert_invalid(bad, "layers must be a list or tuple")

    def test_layer_type(self) -> None:
        for bad in (None, [("A", "1")], "A=1"):
            with self.subTest(bad=bad):
                self.assert_invalid([{}, bad], "layer 1 must be a mapping")

    def test_strict_type(self) -> None:
        self.assert_invalid([], "strict must be a bool", strict=1)

    def test_invalid_names(self) -> None:
        for bad in ("", "1A", "A-B", "A B", "A\n", " A", "A.B", "É", 1, None):
            with self.subTest(bad=bad):
                self.assert_invalid([{bad: "x"}], "layer 0 has an invalid variable name")

    def test_non_string_values(self) -> None:
        for bad in (None, 1, b"x", ["x"], True):
            with self.subTest(bad=bad):
                self.assert_invalid([{"A": bad}], "layer 0 key 'A': value must be a string")

    def test_malformed_templates(self) -> None:
        cases = {
            "$": "must be followed",
            "a$": "must be followed",
            "$A": "must be followed",
            "$(A)": "must be followed",
            "${": "invalid or empty name",
            "${}": "invalid or empty name",
            "${1A}": "invalid or empty name",
            "${ A}": "invalid or empty name",
            "${A": "expected",
            "${A }": "expected",
            "${A-x}": "expected",
            "${A:x}": "expected",
            "${A:}": "expected",
            "${A:=x}": "expected",
            "${A\n}": "expected",
            "${A:-x": "unterminated",
            "${A:-${B}": "unterminated",
            "${A:-${B:-x}": "unterminated",
            "${A:-$}": "must be followed",
        }
        for template, pattern in cases.items():
            with self.subTest(template=template):
                self.assert_invalid([{"X": template}], f"layer 0 key 'X': .*{pattern}")

    def test_malformed_value_in_overridden_layer_rejected(self) -> None:
        self.assert_invalid([{"X": "${"}, {"X": "ok"}], "layer 0 key 'X'")

    def test_error_does_not_leak_value(self) -> None:
        secret = "hunter2"
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env([{"PASSWORD": secret + "${"}])
        self.assertNotIn(secret, str(ctx.exception))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(EnvResolveError, ValueError))


if __name__ == "__main__":
    unittest.main()
