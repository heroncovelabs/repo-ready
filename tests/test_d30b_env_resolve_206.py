import unittest
from collections import OrderedDict

from repo_ready.d30b_env_resolve_206 import (
    EnvCycleError,
    EnvResolveError,
    EnvTemplateError,
    MissingReference,
    Reference,
    Resolution,
    merge_layers,
    parse_template,
    resolve_env,
)


class TestParseTemplate(unittest.TestCase):
    def test_plain_text(self) -> None:
        self.assertEqual(parse_template("hello"), ("hello",))

    def test_empty_string(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_references_and_literals(self) -> None:
        self.assertEqual(
            parse_template("a${X}b${Y:-d}"),
            ("a", Reference("X"), "b", Reference("Y", "d")),
        )

    def test_empty_default_is_kept_distinct_from_none(self) -> None:
        self.assertEqual(parse_template("${X:-}"), (Reference("X", ""),))

    def test_escaped_dollar(self) -> None:
        self.assertEqual(parse_template("$$x$$"), ("$x$",))
        self.assertEqual(parse_template("$$${A}"), ("$", Reference("A")))

    def test_malformed_expressions(self) -> None:
        for bad in (
            "$",
            "a$",
            "$A",
            "${",
            "${}",
            "${A",
            "${1A}",
            "${A-B}",
            "${A:B}",
            "${A:-x",
            "${A:-${B}}",
            "${A:-{}",
            "${A:-$}",
            "${ A}",
            "${A }",
            "${A\n}",
            "${A-}",
        ):
            with self.subTest(bad=bad), self.assertRaises(EnvTemplateError):
                parse_template(bad)

    def test_error_names_key_not_value(self) -> None:
        with self.assertRaises(EnvTemplateError) as ctx:
            parse_template("hunter2$", key="PASSWORD")
        self.assertEqual(str(ctx.exception), "PASSWORD: malformed expression at offset 7")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template(5)  # type: ignore[arg-type]


class TestMergeLayers(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge_layers([]), {})
        self.assertEqual(merge_layers([{}, {}]), {})

    def test_later_layers_win_and_keys_sorted(self) -> None:
        merged = merge_layers([{"B": "1", "A": "1"}, {"B": "2"}, OrderedDict(C="3")])
        self.assertEqual(merged, {"A": "1", "B": "2", "C": "3"})
        self.assertEqual(list(merged), ["A", "B", "C"])

    def test_accepts_tuple_of_layers(self) -> None:
        self.assertEqual(merge_layers(({"A": "x"},)), {"A": "x"})

    def test_rejects_non_sequence_layers(self) -> None:
        for bad in ({"A": "x"}, "A=x", b"A=x", None, 3, {("A", "x")}):
            with self.subTest(bad=bad), self.assertRaises(EnvResolveError):
                merge_layers(bad)  # type: ignore[arg-type]

    def test_rejects_non_mapping_layer(self) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            merge_layers([{"A": "x"}, [("B", "y")]])  # type: ignore[list-item]
        self.assertEqual(str(ctx.exception), "layer 1: must be a mapping")

    def test_rejects_invalid_names(self) -> None:
        for bad in ("", "1A", "A-B", "A B", "A\n", " A", "Ä", 1, None):
            with self.subTest(bad=bad), self.assertRaises(EnvResolveError):
                merge_layers([{bad: "x"}])  # type: ignore[dict-item]

    def test_rejects_non_string_values(self) -> None:
        for bad in (None, 1, True, b"x", ["x"]):
            with self.subTest(bad=bad), self.assertRaises(EnvResolveError) as ctx:
                merge_layers([{"A": "ok"}, {"KEY": bad}])  # type: ignore[dict-item]
            self.assertEqual(str(ctx.exception), "layer 1: value of KEY must be a string")

    def test_boundary_names(self) -> None:
        names = {"_": "1", "a": "2", "Z9": "3", "_" + "x" * 200: "4"}
        self.assertEqual(merge_layers([names]), dict(sorted(names.items())))


class TestResolveEnv(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(resolve_env([]), Resolution({}, ()))
        self.assertEqual(resolve_env([{}]).values, {})
        self.assertTrue(resolve_env([]).ok)

    def test_literal_values_pass_through(self) -> None:
        result = resolve_env([{"A": "x", "B": ""}])
        self.assertEqual(dict(result.values), {"A": "x", "B": ""})

    def test_simple_and_chained_references(self) -> None:
        result = resolve_env([{"HOST": "db", "PORT": "5432", "URL": "${DSN}/app", "DSN": "${HOST}:${PORT}"}])
        self.assertEqual(result.values["DSN"], "db:5432")
        self.assertEqual(result.values["URL"], "db:5432/app")
        self.assertTrue(result.ok)

    def test_layers_override_before_expansion(self) -> None:
        base = {"HOST": "localhost", "URL": "http://${HOST}"}
        override = {"HOST": "example.org"}
        self.assertEqual(resolve_env([base, override]).values["URL"], "http://example.org")

    def test_later_layer_template_can_use_earlier_values(self) -> None:
        result = resolve_env([{"A": "1"}, {"B": "${A}${A}"}])
        self.assertEqual(dict(result.values), {"A": "1", "B": "11"})

    def test_default_used_when_undefined_or_empty(self) -> None:
        result = resolve_env([{"EMPTY": "", "SET": "v", "A": "${UNSET:-d}", "B": "${EMPTY:-d}", "C": "${SET:-d}"}])
        self.assertEqual((result.values["A"], result.values["B"], result.values["C"]), ("d", "d", "v"))
        self.assertEqual(result.missing, ())

    def test_default_used_when_reference_resolves_empty(self) -> None:
        result = resolve_env([{"E": "${F}", "F": "", "A": "${E:-fallback}"}])
        self.assertEqual(result.values["A"], "fallback")

    def test_empty_default(self) -> None:
        result = resolve_env([{"A": "<${UNSET:-}>"}])
        self.assertEqual(result.values["A"], "<>")
        self.assertTrue(result.ok)

    def test_defined_empty_without_default_is_not_missing(self) -> None:
        result = resolve_env([{"E": "", "A": "${E}"}])
        self.assertEqual(result.values["A"], "")
        self.assertTrue(result.ok)

    def test_escaped_dollar_is_not_reexpanded(self) -> None:
        result = resolve_env([{"A": "$${B}", "C": "${A}", "B": "no"}])
        self.assertEqual(result.values["A"], "${B}")
        self.assertEqual(result.values["C"], "${B}")

    def test_missing_keys_reported_sorted_and_deduplicated(self) -> None:
        result = resolve_env([{"Z": "${NOPE}${NOPE}", "A": "${NOPE}-${GONE}", "M": "${A}"}])
        self.assertFalse(result.ok)
        self.assertEqual(result.values["A"], "-")
        self.assertEqual(result.values["M"], "-")
        self.assertEqual(
            result.missing,
            (
                MissingReference("GONE", "A"),
                MissingReference("NOPE", "A"),
                MissingReference("NOPE", "Z"),
            ),
        )

    def test_values_sorted_by_key(self) -> None:
        result = resolve_env([{"c": "3", "a": "${c}", "B": "2"}])
        self.assertEqual(list(result.values), ["B", "a", "c"])

    def test_deterministic_regardless_of_insertion_order(self) -> None:
        items = [("A", "${B}"), ("B", "${C:-x}"), ("D", "${MISSING}"), ("C", "")]
        first = resolve_env([dict(items)])
        second = resolve_env([dict(reversed(items))])
        self.assertEqual(first, second)

    def test_values_are_read_only(self) -> None:
        result = resolve_env([{"A": "x"}])
        with self.assertRaises(TypeError):
            result.values["A"] = "y"  # type: ignore[index]

    def test_inputs_not_mutated(self) -> None:
        layer = {"A": "${B}", "B": "x"}
        resolve_env([layer])
        self.assertEqual(layer, {"A": "${B}", "B": "x"})

    def test_long_chain_does_not_recurse(self) -> None:
        count = 5000
        layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(count)}
        layer[f"V{count}"] = "end"
        result = resolve_env([layer])
        self.assertEqual(result.values["V0"], "end")

    def test_shared_dependency_resolved_once(self) -> None:
        result = resolve_env([{"A": "${C}", "B": "${C}", "C": "${MISSING}"}])
        self.assertEqual(result.missing, (MissingReference("MISSING", "C"),))


class TestCycles(unittest.TestCase):
    def assert_cycle(self, layer: dict[str, str], cycle: tuple[str, ...]) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([layer])
        self.assertEqual(ctx.exception.cycle, cycle)
        self.assertEqual(str(ctx.exception), "reference cycle: " + " -> ".join(cycle))
        self.assertIsInstance(ctx.exception, EnvResolveError)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_self_reference(self) -> None:
        self.assert_cycle({"A": "${A}"}, ("A", "A"))

    def test_self_reference_with_default_is_still_a_cycle(self) -> None:
        self.assert_cycle({"A": "${A:-x}"}, ("A", "A"))

    def test_two_node_cycle(self) -> None:
        self.assert_cycle({"B": "${A}", "A": "${B}"}, ("A", "B", "A"))

    def test_cycle_reported_without_entry_prefix(self) -> None:
        self.assert_cycle({"A": "${B}", "B": "${C}", "C": "${B}"}, ("B", "C", "B"))

    def test_cycle_hidden_behind_resolved_keys(self) -> None:
        self.assert_cycle({"A": "ok", "B": "${A}${C}", "C": "${D}", "D": "${A}${C}"}, ("C", "D", "C"))

    def test_override_can_break_cycle(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${A}"}, {"B": "x"}])
        self.assertEqual(dict(result.values), {"A": "x", "B": "x"})

    def test_malformed_template_reported_before_cycles(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env([{"A": "${A}", "Z": "${"}])


if __name__ == "__main__":
    unittest.main()
