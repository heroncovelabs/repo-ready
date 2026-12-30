import dataclasses
import unittest
from types import MappingProxyType

from repo_ready.d30a_env_resolve_156 import (
    DEFAULT_MAX_DEPTH,
    CycleError,
    EnvResolveError,
    MissingReference,
    MissingVariableError,
    Resolution,
    ResolvedVariable,
    TemplateSyntaxError,
    resolve,
)


def values(*layers, **kwargs) -> dict[str, str]:
    return resolve(list(layers), **kwargs).as_dict()


class TestHappyPath(unittest.TestCase):
    def test_plain_values_pass_through(self) -> None:
        self.assertEqual(values({"A": "1", "B": "two words"}), {"A": "1", "B": "two words"})

    def test_references_and_chains(self) -> None:
        env = {"HOST": "db", "PORT": "5432", "ADDR": "${HOST}:${PORT}", "URL": "pg://${ADDR}/app"}
        self.assertEqual(values(env)["URL"], "pg://db:5432/app")

    def test_later_layers_override_and_record_source(self) -> None:
        result = resolve([{"A": "base", "B": "${A}"}, {}, {"A": "override"}])
        self.assertEqual(
            result.variables,
            (ResolvedVariable("A", "override", 2), ResolvedVariable("B", "override", 0)),
        )

    def test_override_can_remove_a_reference(self) -> None:
        self.assertEqual(values({"A": "${MISSING}"}, {"A": "fixed"}), {"A": "fixed"})

    def test_default_used_when_undefined_or_empty(self) -> None:
        env = {"EMPTY": "", "SET": "yes", "X": "${UNSET:-d1}", "Y": "${EMPTY:-d2}", "Z": "${SET:-d3}"}
        result = values(env)
        self.assertEqual((result["X"], result["Y"], result["Z"]), ("d1", "d2", "yes"))

    def test_default_resolving_to_empty_counts_as_empty(self) -> None:
        self.assertEqual(values({"E": "${N:-}", "V": "${E:-fallback}"})["V"], "fallback")

    def test_empty_default_and_plain_empty_reference(self) -> None:
        self.assertEqual(values({"E": "", "A": "[${N:-}]", "B": "[${E}]"}), {"A": "[]", "B": "[]", "E": ""})

    def test_nested_defaults(self) -> None:
        env = {"C": "c", "V": "${A:-${B:-${C}}}", "W": "${A:-x${B:-y}z}"}
        self.assertEqual(values(env), {"C": "c", "V": "c", "W": "xyz"})

    def test_default_is_lazy(self) -> None:
        self.assertEqual(values({"A": "a", "B": "${A:-${MISSING}}"})["B"], "a")

    def test_dollar_escape(self) -> None:
        self.assertEqual(values({"P": "cost $$5 $${A}", "Q": "$$$$"}), {"P": "cost $5 ${A}", "Q": "$$"})

    def test_default_text_keeps_other_characters(self) -> None:
        self.assertEqual(values({"A": "${X:-a:-b {c} d}"})["A"], "a:-b {c d}")

    def test_unicode_values(self) -> None:
        self.assertEqual(values({"G": "héllo", "M": "${G} wörld ✓"})["M"], "héllo wörld ✓")

    def test_accepts_tuple_and_any_mapping(self) -> None:
        result = resolve((MappingProxyType({"A": "1"}),))
        self.assertEqual(result.as_dict(), {"A": "1"})


class TestEdgeCases(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(resolve([]), Resolution(()))
        self.assertEqual(resolve([{}, {}]).as_dict(), {})
        self.assertEqual(values({"A": ""}), {"A": ""})

    def test_results_are_sorted_regardless_of_insertion_order(self) -> None:
        first = resolve([{"b": "${a}", "_z": "1", "a": "x"}])
        second = resolve([{"a": "x"}, {"_z": "1", "b": "${a}"}])
        self.assertEqual([v.name for v in first.variables], ["_z", "a", "b"])
        self.assertEqual(first.as_dict(), second.as_dict())

    def test_is_deterministic(self) -> None:
        env = [{"A": "${B}", "B": "${C:-c}", "D": "$$"}]
        self.assertEqual(resolve(env), resolve(env))

    def test_does_not_mutate_inputs(self) -> None:
        layer = {"A": "${B:-x}"}
        resolve([layer])
        self.assertEqual(layer, {"A": "${B:-x}"})

    def test_results_are_frozen(self) -> None:
        variable = resolve([{"A": "1"}]).variables[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            variable.value = "2"  # type: ignore[misc]

    def test_max_depth_boundary(self) -> None:
        chain = {f"V{i}": f"${{V{i + 1}}}" for i in range(3)}
        chain["V3"] = "end"
        self.assertEqual(values(chain, max_depth=4)["V0"], "end")
        with self.assertRaises(EnvResolveError):
            values(chain, max_depth=3)

    def test_default_depth_handles_long_chains(self) -> None:
        chain = {f"V{i:03d}": f"${{V{i + 1:03d}}}" for i in range(DEFAULT_MAX_DEPTH - 1)}
        chain[f"V{DEFAULT_MAX_DEPTH - 1:03d}"] = "end"
        self.assertEqual(values(chain)["V000"], "end")
        chain[f"V{DEFAULT_MAX_DEPTH - 1:03d}"] = f"${{V{DEFAULT_MAX_DEPTH:03d}}}"
        chain[f"V{DEFAULT_MAX_DEPTH:03d}"] = "end"
        with self.assertRaises(EnvResolveError):
            values(chain)


class TestCycles(unittest.TestCase):
    def test_self_reference(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            values({"A": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_self_reference_through_default(self) -> None:
        with self.assertRaises(CycleError):
            values({"A": "${A:-x}"})

    def test_multi_step_cycle_reported_from_first_sorted_key(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            values({"C": "${A}", "B": "${C}", "A": "${B}", "OK": "1"})
        self.assertEqual(ctx.exception.cycle, ("A", "B", "C", "A"))
        self.assertIn("A -> B -> C -> A", str(ctx.exception))

    def test_cycle_reached_through_used_default(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            values({"A": "${UNSET:-${B}}", "B": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_unused_default_does_not_create_cycle(self) -> None:
        self.assertEqual(values({"A": "a", "B": "${A:-${B}}"})["B"], "a")

    def test_cycle_is_an_env_resolve_error(self) -> None:
        self.assertTrue(issubclass(CycleError, EnvResolveError))
        self.assertTrue(issubclass(EnvResolveError, ValueError))


class TestMissing(unittest.TestCase):
    def test_reports_every_missing_reference_sorted(self) -> None:
        env = {"Z": "${M2}", "A": "${M1}${M2}", "OK": "${M1:-fine}", "B": "${A}"}
        with self.assertRaises(MissingVariableError) as ctx:
            values(env)
        self.assertEqual(
            ctx.exception.missing,
            (MissingReference("A", "M1"), MissingReference("A", "M2"), MissingReference("Z", "M2")),
        )
        self.assertIn("${M1} (referenced by A)", str(ctx.exception))

    def test_missing_inside_used_default(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            values({"A": "${X:-${Y}}"})
        self.assertEqual(ctx.exception.missing, (MissingReference("A", "Y"),))

    def test_names_are_case_sensitive(self) -> None:
        with self.assertRaises(MissingVariableError):
            values({"home": "x", "A": "${HOME}"})


class TestInvalidInput(unittest.TestCase):
    def test_rejects_non_sequence_layers(self) -> None:
        for bad in (None, "A=1", b"A=1", {"A": "1"}, 3, {("A", "1")}):
            with self.subTest(bad=bad), self.assertRaises(EnvResolveError):
                resolve(bad)  # type: ignore[arg-type]

    def test_rejects_non_mapping_layer(self) -> None:
        for bad in ([("A", "1")], "A=1", None, 1):
            with self.subTest(bad=bad), self.assertRaises(EnvResolveError):
                resolve([{}, bad])  # type: ignore[list-item]

    def test_rejects_invalid_names(self) -> None:
        for name in ("", "1A", "A-B", "A B", " A", "A\n", "É", "A.B", 1, None):
            with self.subTest(name=name), self.assertRaises(EnvResolveError):
                resolve([{name: "x"}])  # type: ignore[dict-item]

    def test_rejects_invalid_values(self) -> None:
        for value in (None, 1, True, b"x", ["x"], "a\0b"):
            with self.subTest(value=value), self.assertRaises(EnvResolveError):
                resolve([{"A": value}])  # type: ignore[dict-item]

    def test_rejects_invalid_max_depth(self) -> None:
        for depth in (0, -1, True, 1.5, "3", None):
            with self.subTest(depth=depth), self.assertRaises(EnvResolveError):
                resolve([], max_depth=depth)  # type: ignore[arg-type]

    def test_rejects_malformed_templates(self) -> None:
        bad = [
            "$",
            "a$",
            "$A",
            "${",
            "${A",
            "${}",
            "${:-x}",
            "${1A}",
            "${A B}",
            "${A-x}",
            "${A:x}",
            "${A:-x",
            "${A:-${B}",
            "${A:-${B:-}",
            "${A }",
            "${A\n}",
            "${É}",
            "x ${A:-$} y",
        ]
        for template in bad:
            with self.subTest(template=template), self.assertRaises(TemplateSyntaxError):
                values({"KEY": template, "A": "a", "B": "b"})

    def test_syntax_error_details(self) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            values({"KEY": "ok ${A-x}", "A": "a"})
        self.assertEqual((ctx.exception.key, ctx.exception.offset), ("KEY", 6))
        self.assertTrue(str(ctx.exception).startswith("KEY: "))

    def test_syntax_error_in_unreferenced_overridden_layer_is_ignored(self) -> None:
        self.assertEqual(values({"A": "${"}, {"A": "ok"}), {"A": "ok"})


if __name__ == "__main__":
    unittest.main()
