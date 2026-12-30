import unittest
from collections import OrderedDict

from repo_ready.d30b_env_resolve_076 import (
    CycleError,
    EnvResolveError,
    MissingReference,
    MissingVariableError,
    ResolvedEnv,
    resolve_env,
)


class TestResolveEnvHappyPath(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(resolve_env([]), ResolvedEnv(values={}, sources={}))
        self.assertEqual(resolve_env(({}, {})), ResolvedEnv(values={}, sources={}))

    def test_plain_values_pass_through(self) -> None:
        result = resolve_env([{"HOST": "localhost", "EMPTY": "", "BRACES": "{x}"}])
        self.assertEqual(result.values, {"BRACES": "{x}", "EMPTY": "", "HOST": "localhost"})
        self.assertEqual(result.sources, {"BRACES": 0, "EMPTY": 0, "HOST": 0})

    def test_later_layers_override_earlier(self) -> None:
        result = resolve_env([{"A": "base", "B": "keep"}, {"A": "override"}, {"C": "new"}])
        self.assertEqual(result.values, {"A": "override", "B": "keep", "C": "new"})
        self.assertEqual(result.sources, {"A": 1, "B": 0, "C": 2})

    def test_references_across_layers(self) -> None:
        result = resolve_env([
            {"HOST": "db", "PORT": "5432"},
            {"URL": "postgres://${HOST}:${PORT}/app"},
            {"HOST": "prod-db"},
        ])
        self.assertEqual(result.values["URL"], "postgres://prod-db:5432/app")

    def test_chained_references(self) -> None:
        result = resolve_env([{"A": "${B}-a", "B": "${C}-b", "C": "c"}])
        self.assertEqual(result.values, {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_default_used_when_undefined_or_empty(self) -> None:
        result = resolve_env([{
            "EMPTY": "",
            "SET": "value",
            "R1": "${MISSING:-fallback}",
            "R2": "${EMPTY:-fallback}",
            "R3": "${SET:-fallback}",
            "R4": "${MISSING:-}",
            "R5": "${EMPTY}",
        }])
        self.assertEqual(
            {key: result.values[key] for key in ("R1", "R2", "R3", "R4", "R5")},
            {"R1": "fallback", "R2": "fallback", "R3": "value", "R4": "", "R5": ""},
        )

    def test_default_may_contain_punctuation(self) -> None:
        result = resolve_env([{"URL": "${API:-http://x:8080/a?b=c&d}"}])
        self.assertEqual(result.values["URL"], "http://x:8080/a?b=c&d")

    def test_dollar_escape(self) -> None:
        result = resolve_env([{"A": "x", "PRICE": "$$5 ${A} $${A} $$$$"}])
        self.assertEqual(result.values["PRICE"], "$5 x ${A} $$")

    def test_escaped_text_is_not_reexpanded(self) -> None:
        result = resolve_env([{"A": "$${B}", "C": "${A}"}])
        self.assertEqual(result.values["C"], "${B}")

    def test_output_is_sorted_and_deterministic(self) -> None:
        layers = [OrderedDict([("Z", "${A}"), ("M", "m"), ("A", "a")])]
        first = resolve_env(layers)
        self.assertEqual(list(first.values), ["A", "M", "Z"])
        self.assertEqual(list(first.sources), ["A", "M", "Z"])
        self.assertEqual(first, resolve_env(layers))

    def test_inputs_are_not_mutated(self) -> None:
        layer = {"A": "${B}", "B": "b"}
        resolve_env([layer])
        self.assertEqual(layer, {"A": "${B}", "B": "b"})

    def test_long_chain_does_not_recurse(self) -> None:
        count = 5000
        layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(count)}
        layer[f"V{count}"] = "end"
        self.assertEqual(resolve_env([layer]).values["V0"], "end")


class TestCycles(unittest.TestCase):
    def test_self_reference(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_env([{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_multi_key_cycle_reports_path(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_env([{"A": "${B}", "B": "${C}", "C": "${A}", "D": "d"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "C", "A"))
        self.assertIn("A -> B -> C -> A", str(ctx.exception))

    def test_cycle_through_default_reference(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_env([{"A": "${B:-x}", "B": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_cycle_reached_from_non_cyclic_key(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_env([{"A": "${X}", "X": "${Y}", "Y": "${X}"}])
        self.assertEqual(ctx.exception.cycle, ("X", "Y", "X"))

    def test_cycle_is_an_env_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"A": "${B}", "B": "${A}"}])

    def test_diamond_is_not_a_cycle(self) -> None:
        result = resolve_env([{"A": "${B}${C}", "B": "${D}", "C": "${D}", "D": "d"}])
        self.assertEqual(result.values["A"], "dd")


class TestMissing(unittest.TestCase):
    def test_reports_all_missing_references_sorted(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env([{"Z": "${NOPE}", "A": "${GONE} ${NOPE}", "OK": "fine"}])
        self.assertEqual(
            ctx.exception.missing,
            (
                MissingReference("A", "GONE"),
                MissingReference("A", "NOPE"),
                MissingReference("Z", "NOPE"),
            ),
        )
        self.assertEqual(str(ctx.exception), "undefined variables referenced: A -> GONE, A -> NOPE, Z -> NOPE")

    def test_only_root_cause_reported_for_dependents(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env([{"A": "${B}", "B": "${C}", "D": "${A:-fallback}"}])
        self.assertEqual(ctx.exception.missing, (MissingReference("B", "C"),))

    def test_missing_is_an_env_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"A": "${B}"}])


class TestInvalidInput(unittest.TestCase):
    def test_rejects_non_sequence_layers(self) -> None:
        for layers in (None, {"A": "a"}, "A=a", 3, iter([{}])):
            with self.subTest(layers=layers), self.assertRaises(TypeError):
                resolve_env(layers)

    def test_rejects_non_mapping_layer(self) -> None:
        for layer in (None, [("A", "a")], "A=a", 1):
            with self.subTest(layer=layer), self.assertRaises(TypeError):
                resolve_env([{}, layer])

    def test_rejects_non_string_keys_and_values(self) -> None:
        for layer in ({1: "a"}, {None: "a"}, {"A": 1}, {"A": None}, {"A": True}, {"A": b"a"}):
            with self.subTest(layer=layer), self.assertRaises(TypeError):
                resolve_env([layer])

    def test_rejects_invalid_names(self) -> None:
        for name in ("", "1A", "A-B", "A B", "A\n", " A", "A.B", "Ä"):
            with self.subTest(name=name), self.assertRaises(EnvResolveError):
                resolve_env([{name: "x"}])

    def test_rejects_malformed_templates(self) -> None:
        bad = [
            "$",
            "trailing $",
            "$A",
            "${",
            "${}",
            "${A",
            "${1A}",
            "${A-B}",
            "${A:default}",
            "${A:-x",
            "${A:-${B}}",
            "${A:-a$b}",
            "${A:-{b}",
            "${ A}",
            "${A }",
            "${A\n}",
            "ok ${B} then $",
        ]
        for template in bad:
            with self.subTest(template=template), self.assertRaises(EnvResolveError) as ctx:
                resolve_env([{"B": "b", "KEY": template}])
            self.assertIn("'KEY'", str(ctx.exception))

    def test_malformed_template_in_overridden_layer_is_ignored(self) -> None:
        result = resolve_env([{"A": "${broken"}, {"A": "fixed"}])
        self.assertEqual(result.values, {"A": "fixed"})


if __name__ == "__main__":
    unittest.main()
