import unittest
from types import MappingProxyType

from repo_ready.d28f_env_resolve_016 import (
    MAX_DEPTH,
    EnvResolveError,
    MissingKey,
    ResolveResult,
    merge_layers,
    resolve,
)


class TestMergeLayers(unittest.TestCase):
    def test_later_layers_override_and_keys_are_sorted(self) -> None:
        merged = merge_layers([{"B": "1", "A": "base"}, {"A": "override"}, MappingProxyType({"C": ""})])
        self.assertEqual(merged, {"A": "override", "B": "1", "C": ""})
        self.assertEqual(list(merged), ["A", "B", "C"])

    def test_empty_inputs(self) -> None:
        self.assertEqual(merge_layers([]), {})
        self.assertEqual(merge_layers(({}, {})), {})

    def test_rejects_malformed_layers(self) -> None:
        bad = [
            None,
            "A=1",
            b"A=1",
            {"A": "1"},
            [["A", "1"]],
            [{"": "x"}],
            [{"1A": "x"}],
            [{"A-B": "x"}],
            [{"A B": "x"}],
            [{3: "x"}],
            [{"A": 1}],
            [{"A": None}],
            [{"A": "ok"}, {"B": b"bytes"}],
        ]
        for layers in bad:
            with self.subTest(layers=layers), self.assertRaises(EnvResolveError):
                merge_layers(layers)

    def test_error_names_offending_layer(self) -> None:
        with self.assertRaisesRegex(EnvResolveError, r"layer 1: value of B must be a string, got int"):
            merge_layers([{"A": "x"}, {"B": 2}])


class TestResolveHappyPaths(unittest.TestCase):
    def test_plain_values_and_references(self) -> None:
        result = resolve([{"HOST": "localhost", "PORT": "5432", "URL": "db://${HOST}:${PORT}/app"}])
        self.assertEqual(result.values, {"HOST": "localhost", "PORT": "5432", "URL": "db://localhost:5432/app"})
        self.assertEqual(result.missing, ())
        self.assertEqual(result.cycles, ())
        self.assertTrue(result.ok)

    def test_references_resolve_across_layers_using_final_values(self) -> None:
        result = resolve([{"NAME": "base", "GREETING": "hi ${NAME}"}, {"NAME": "prod"}])
        self.assertEqual(result.values["GREETING"], "hi prod")

    def test_default_used_when_unset_or_empty(self) -> None:
        result = resolve([{"EMPTY": "", "SET": "v", "A": "${UNSET:-d1}", "B": "${EMPTY:-d2}", "C": "${SET:-d3}"}])
        self.assertEqual(result.values["A"], "d1")
        self.assertEqual(result.values["B"], "d2")
        self.assertEqual(result.values["C"], "v")
        self.assertTrue(result.ok)

    def test_empty_default_and_nested_defaults(self) -> None:
        layer = {"FALLBACK": "fb", "A": "[${X:-}]", "B": "${X:-${Y:-${FALLBACK}}}", "C": "${X:-a${FALLBACK}b}"}
        result = resolve([layer])
        self.assertEqual(result.values["A"], "[]")
        self.assertEqual(result.values["B"], "fb")
        self.assertEqual(result.values["C"], "afbb")

    def test_unused_default_is_not_evaluated(self) -> None:
        result = resolve([{"SET": "v", "A": "${SET:-${MISSING}}"}])
        self.assertEqual(result.values["A"], "v")
        self.assertEqual(result.missing, ())

    def test_dollar_escapes_and_literal_dollars(self) -> None:
        result = resolve([{"A": "$${NOT_A_REF}", "B": "cost $5 $HOME", "C": "$$$$", "D": "end$", "E": "}{"}])
        self.assertEqual(result.values["A"], "${NOT_A_REF}")
        self.assertEqual(result.values["B"], "cost $5 $HOME")
        self.assertEqual(result.values["C"], "$$")
        self.assertEqual(result.values["D"], "end$")
        self.assertEqual(result.values["E"], "}{")

    def test_default_may_contain_colons_and_dashes(self) -> None:
        result = resolve([{"A": "${X:-http://h:80/a-b}"}])
        self.assertEqual(result.values["A"], "http://h:80/a-b")

    def test_empty_inputs(self) -> None:
        self.assertEqual(resolve([]), ResolveResult(values={}, missing=(), cycles=()))
        self.assertEqual(resolve([{"A": ""}]).values, {"A": ""})

    def test_is_deterministic_regardless_of_input_order(self) -> None:
        forward = {"A": "${B}${M1}", "B": "${C}", "C": "${M2}", "X": "${Y}", "Y": "${X}"}
        backward = dict(reversed(list(forward.items())))
        first, second = resolve([forward]), resolve([backward])
        self.assertEqual(first, second)
        self.assertEqual(list(first.values), ["A", "B", "C"])


class TestDiagnostics(unittest.TestCase):
    def test_missing_keys_expand_empty_and_are_reported_sorted(self) -> None:
        result = resolve([{"Z": "${NOPE}", "A": "x${NOPE}y${ALSO}", "B": "${A}"}])
        self.assertEqual(result.values, {"A": "xy", "B": "xy", "Z": ""})
        self.assertEqual(
            result.missing,
            (MissingKey("ALSO", "A"), MissingKey("NOPE", "A"), MissingKey("NOPE", "Z")),
        )
        self.assertFalse(result.ok)

    def test_missing_inside_default_is_attributed_to_owner(self) -> None:
        result = resolve([{"A": "${X:-${Y}}"}])
        self.assertEqual(result.missing, (MissingKey("Y", "A"),))

    def test_self_reference_is_a_cycle(self) -> None:
        result = resolve([{"A": "${A}", "B": "${B:-fallback}", "OK": "1"}])
        self.assertEqual(result.values, {"OK": "1"})
        self.assertEqual(result.cycles, (("A",), ("B",)))

    def test_cycles_are_canonical_and_exclude_dependents(self) -> None:
        result = resolve([{"C": "${A}", "A": "${B}", "B": "${C}", "D": "${B}!", "E": "fine"}])
        self.assertEqual(result.cycles, (("A", "B", "C"),))
        self.assertEqual(result.values, {"E": "fine"})

    def test_multiple_cycles_through_shared_node(self) -> None:
        result = resolve([{"A": "${B}", "B": "${A}${C}", "C": "${B}"}])
        self.assertEqual(result.cycles, (("A", "B"), ("B", "C")))
        self.assertEqual(result.values, {})

    def test_cycle_via_used_default(self) -> None:
        result = resolve([{"A": "${UNSET:-${B}}", "B": "${A}"}])
        self.assertEqual(result.cycles, (("A", "B"),))

    def test_strict_mode_raises_with_all_diagnostics(self) -> None:
        with self.assertRaises(EnvResolveError) as caught:
            resolve([{"A": "${B}", "B": "${A}", "C": "${GONE}"}], strict=True)
        self.assertEqual(
            str(caught.exception),
            "unresolved environment: missing GONE (referenced by C); cycle A -> B -> A",
        )

    def test_strict_mode_passes_clean_input(self) -> None:
        result = resolve([{"A": "1", "B": "${A}"}], strict=True)
        self.assertEqual(result.values, {"A": "1", "B": "1"})


class TestBoundaries(unittest.TestCase):
    @staticmethod
    def chain(length: int) -> dict[str, str]:
        layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(length - 1)}
        layer[f"V{length - 1}"] = "leaf"
        return layer

    def test_chain_at_max_depth_resolves(self) -> None:
        result = resolve([self.chain(MAX_DEPTH)])
        self.assertEqual(result.values["V0"], "leaf")
        self.assertEqual(len(result.values), MAX_DEPTH)

    def test_chain_beyond_max_depth_raises(self) -> None:
        with self.assertRaisesRegex(EnvResolveError, "deeper than"):
            resolve([self.chain(MAX_DEPTH + 1)])

    def test_single_character_names(self) -> None:
        self.assertEqual(resolve([{"_": "u", "a": "${_}"}]).values, {"_": "u", "a": "u"})


class TestInvalidInput(unittest.TestCase):
    def test_rejects_malformed_templates(self) -> None:
        bad = [
            "${",
            "${A",
            "${}",
            "${ A}",
            "${1A}",
            "${A-B}",
            "${A:B}",
            "${A:=x}",
            "${A:-",
            "${A:-${B}",
            "${A:-x",
            "${A.B}",
        ]
        for template in bad:
            with self.subTest(template=template), self.assertRaises(EnvResolveError):
                resolve([{"OWNER": template}])

    def test_malformed_template_is_rejected_even_if_unused(self) -> None:
        with self.assertRaisesRegex(EnvResolveError, r"^UNUSED: "):
            resolve([{"A": "ok", "UNUSED": "${bad name}"}])

    def test_rejects_invalid_layers_and_flags(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve({"A": "1"})
        with self.assertRaises(EnvResolveError):
            resolve([{"A": 1}])
        with self.assertRaises(EnvResolveError):
            resolve([], strict="yes")

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(EnvResolveError, ValueError))


if __name__ == "__main__":
    unittest.main()
