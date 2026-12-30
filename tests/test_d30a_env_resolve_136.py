import unittest
from types import MappingProxyType

from repo_ready.d30a_env_resolve_136 import (
    MAX_DEFAULT_NESTING,
    MAX_REFERENCE_DEPTH,
    EnvCycleError,
    EnvResolution,
    EnvResolveError,
    EnvTemplateError,
    Literal,
    MissingKey,
    Reference,
    merge_layers,
    parse_template,
    resolve_env,
)


class TestParseTemplate(unittest.TestCase):
    def test_plain_and_empty(self) -> None:
        self.assertEqual(parse_template(""), ())
        self.assertEqual(parse_template("plain } text"), (Literal("plain } text"),))

    def test_references_and_escape(self) -> None:
        self.assertEqual(
            parse_template("a${X}$$b${Y:-d${Z}}"),
            (
                Literal("a"),
                Reference("X"),
                Literal("$b"),
                Reference("Y", (Literal("d"), Reference("Z"))),
            ),
        )

    def test_empty_default(self) -> None:
        self.assertEqual(parse_template("${X:-}"), (Reference("X", ()),))

    def test_nesting_boundary(self) -> None:
        text = "${A:-" * MAX_DEFAULT_NESTING + "}" * MAX_DEFAULT_NESTING
        self.assertEqual(len(parse_template(text)), 1)
        with self.assertRaises(EnvTemplateError):
            parse_template("${A:-" + text + "}")

    def test_rejects_malformed(self) -> None:
        for text in ("$", "$X", "a$", "${", "${X", "${X:-", "${}", "${1X}", "${X-d}", "${X:d}", "${X }", "${X:-${Y}"):
            with self.subTest(text=text), self.assertRaises(EnvTemplateError):
                parse_template(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"${X}"):
            with self.subTest(value=value), self.assertRaises(EnvResolveError):
                parse_template(value)


class TestMergeLayers(unittest.TestCase):
    def test_later_layers_win_and_keys_sorted(self) -> None:
        merged = merge_layers([{"B": "1", "A": "1"}, MappingProxyType({"B": "2"}), {}])
        self.assertEqual(merged, {"A": "1", "B": "2"})
        self.assertEqual(list(merged), ["A", "B"])

    def test_empty(self) -> None:
        self.assertEqual(merge_layers([]), {})
        self.assertEqual(merge_layers(()), {})

    def test_rejects_bad_layers(self) -> None:
        for layers in (None, "A=1", b"A=1", {"A": "1"}, [["A", "1"]], [None]):
            with self.subTest(layers=layers), self.assertRaises(EnvResolveError):
                merge_layers(layers)

    def test_rejects_bad_records(self) -> None:
        bad = [
            {"": "x"},
            {"1A": "x"},
            {"A-B": "x"},
            {"A\n": "x"},
            {" A": "x"},
            {1: "x"},
            {"A": 1},
            {"A": None},
            {"A": True},
            {"A": "a\x00b"},
        ]
        for layer in bad:
            with self.subTest(layer=layer), self.assertRaises(EnvResolveError):
                merge_layers([{"OK": "1"}, layer])


class TestResolveEnv(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(resolve_env([]), EnvResolution(values={}, missing=()))
        self.assertTrue(resolve_env([]).ok)

    def test_layered_resolution(self) -> None:
        result = resolve_env(
            [
                {"HOST": "localhost", "PORT": "5432", "URL": "db://${HOST}:${PORT}/${NAME:-app}"},
                {"HOST": "db.internal"},
            ]
        )
        self.assertEqual(result.values["URL"], "db://db.internal:5432/app")
        self.assertEqual(list(result.values), ["HOST", "PORT", "URL"])
        self.assertTrue(result.ok)

    def test_override_can_reference_lower_value_names(self) -> None:
        result = resolve_env([{"A": "x", "B": "${A}"}, {"A": "y${C:-z}"}])
        self.assertEqual(result.values, {"A": "yz", "B": "yz"})

    def test_default_used_for_unset_and_empty(self) -> None:
        result = resolve_env([{"EMPTY": "", "SET": "v", "R": "${EMPTY:-e}|${UNSET:-u}|${SET:-s}|${EMPTY}"}])
        self.assertEqual(result.values["R"], "e|u|v|")
        self.assertEqual(result.missing, ())

    def test_nested_defaults_and_escape(self) -> None:
        result = resolve_env([{"B": "b", "R": "$${A:-${C:-${B}}}$$"}])
        self.assertEqual(result.values["R"], "${A:-b}$")
        result = resolve_env([{"B": "b", "R": "${A:-${C:-${B}}}"}])
        self.assertEqual(result.values["R"], "b")

    def test_values_are_not_reexpanded(self) -> None:
        result = resolve_env([{"A": "$${B}", "B": "x", "C": "${A}"}])
        self.assertEqual(result.values["C"], "${B}")

    def test_missing_keys_are_reported_sorted(self) -> None:
        result = resolve_env([{"Z": "${NOPE}", "A": "${NOPE}-${GONE}-${GONE}", "D": "${OTHER:-${GONE}}"}])
        self.assertEqual(result.values, {"A": "--", "D": "", "Z": ""})
        self.assertEqual(
            result.missing,
            (MissingKey("GONE", "A"), MissingKey("GONE", "D"), MissingKey("NOPE", "A"), MissingKey("NOPE", "Z")),
        )
        self.assertFalse(result.ok)

    def test_unused_default_is_not_evaluated(self) -> None:
        result = resolve_env([{"A": "${B:-${A}${NOPE}}", "B": "b"}])
        self.assertEqual(result.values["A"], "b")
        self.assertEqual(result.missing, ())

    def test_cycles_are_detected(self) -> None:
        cases = [
            ([{"A": "${A}"}], ("A", "A")),
            ([{"A": "${B}", "B": "${C}", "C": "${A}"}], ("A", "B", "C", "A")),
            ([{"A": "x${B}", "B": "${C:-${B}}"}], ("B", "B")),
            ([{"A": "${B}"}, {"B": "${A:-x}"}], ("A", "B", "A")),
        ]
        for layers, cycle in cases:
            with self.subTest(layers=layers), self.assertRaises(EnvCycleError) as ctx:
                resolve_env(layers)
            self.assertEqual(ctx.exception.cycle, cycle)
            self.assertIn(" -> ".join(cycle), str(ctx.exception))

    def test_reference_depth_boundary(self) -> None:
        def chain(length: int) -> dict[str, str]:
            layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(length - 1)}
            layer[f"V{length - 1}"] = "end"
            return layer

        self.assertEqual(resolve_env([chain(MAX_REFERENCE_DEPTH)]).values["V0"], "end")
        with self.assertRaises(EnvResolveError):
            resolve_env([chain(MAX_REFERENCE_DEPTH + 1)])

    def test_malformed_template_names_the_key(self) -> None:
        with self.assertRaises(EnvTemplateError) as ctx:
            resolve_env([{"GOOD": "ok", "BAD": "cost $5"}])
        self.assertTrue(str(ctx.exception).startswith("BAD: "))

    def test_malformed_overridden_value_is_ignored(self) -> None:
        self.assertEqual(resolve_env([{"A": "${"}, {"A": "fine"}]).values, {"A": "fine"})

    def test_deterministic(self) -> None:
        layers = [{"C": "${B}${X}", "B": "${A}${Y}", "A": "a"}]
        reordered = [{"A": "a", "B": "${A}${Y}", "C": "${B}${X}"}]
        self.assertEqual(resolve_env(layers), resolve_env(reordered))
        self.assertEqual(resolve_env(layers), resolve_env(layers))

    def test_input_is_not_mutated(self) -> None:
        layer = {"A": "${B:-x}"}
        resolve_env([layer])
        self.assertEqual(layer, {"A": "${B:-x}"})

    def test_invalid_input(self) -> None:
        for layers in (None, {"A": "1"}, [{"A": 1}], [{"a b": "1"}]):
            with self.subTest(layers=layers), self.assertRaises(EnvResolveError):
                resolve_env(layers)


if __name__ == "__main__":
    unittest.main()
