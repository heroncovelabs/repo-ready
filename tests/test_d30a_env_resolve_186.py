import dataclasses
import unittest
from collections import OrderedDict

from repo_ready.d30a_env_resolve_186 import (
    EnvResolveError,
    MissingReference,
    Resolution,
    resolve_env,
)


class TestHappyPaths(unittest.TestCase):
    def test_plain_values(self) -> None:
        result = resolve_env([{"B": "two", "A": "one"}])
        self.assertEqual(dict(result.values), {"A": "one", "B": "two"})
        self.assertEqual((result.missing, result.cycles, result.unresolved), ((), (), ()))
        self.assertTrue(result.ok)

    def test_later_layers_override(self) -> None:
        result = resolve_env([{"HOST": "localhost", "PORT": "80"}, {"PORT": "8080"}])
        self.assertEqual(dict(result.values), {"HOST": "localhost", "PORT": "8080"})

    def test_reference_across_layers(self) -> None:
        layers = [{"HOST": "db", "URL": "http://${HOST}:${PORT}/"}, {"PORT": "5432"}]
        self.assertEqual(resolve_env(layers).values["URL"], "http://db:5432/")

    def test_override_changes_dependents(self) -> None:
        layers = [{"HOST": "db", "URL": "${HOST}"}, {"HOST": "replica"}]
        self.assertEqual(resolve_env(layers).values["URL"], "replica")

    def test_chained_references(self) -> None:
        result = resolve_env([{"A": "${B}-a", "B": "${C}-b", "C": "c"}])
        self.assertEqual(dict(result.values), {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_default_for_undefined_name(self) -> None:
        result = resolve_env([{"MODE": "${ENV_MODE:-dev}"}])
        self.assertEqual(result.values["MODE"], "dev")
        self.assertTrue(result.ok)

    def test_default_for_empty_value(self) -> None:
        result = resolve_env([{"EMPTY": "", "X": "${EMPTY:-fallback}", "Y": "${EMPTY}"}])
        self.assertEqual(result.values["X"], "fallback")
        self.assertEqual(result.values["Y"], "")

    def test_default_ignored_when_value_present(self) -> None:
        self.assertEqual(resolve_env([{"A": "set", "B": "${A:-unused}"}]).values["B"], "set")

    def test_empty_default(self) -> None:
        self.assertEqual(resolve_env([{"A": "<${NOPE:-}>"}]).values["A"], "<>")

    def test_nested_default_references(self) -> None:
        layers = [{"BASE": "/srv", "DIR": "${DATA_DIR:-${BASE}/data}"}]
        self.assertEqual(resolve_env(layers).values["DIR"], "/srv/data")

    def test_deeply_nested_defaults(self) -> None:
        result = resolve_env([{"A": "${X:-${Y:-${Z:-deep}}}"}])
        self.assertEqual(result.values["A"], "deep")

    def test_dollar_escape(self) -> None:
        result = resolve_env([{"PRICE": "$$5 and $${NOT_A_REF}"}])
        self.assertEqual(result.values["PRICE"], "$5 and ${NOT_A_REF}")

    def test_escape_inside_default(self) -> None:
        self.assertEqual(resolve_env([{"A": "${NOPE:-$$x}"}]).values["A"], "$x")

    def test_literal_closing_brace_outside_reference(self) -> None:
        self.assertEqual(resolve_env([{"A": "{x} }"}]).values["A"], "{x} }")

    def test_default_may_contain_colon_and_dash(self) -> None:
        self.assertEqual(resolve_env([{"A": "${NOPE:-a:-b-c}"}]).values["A"], "a:-b-c")

    def test_repeated_reference(self) -> None:
        self.assertEqual(resolve_env([{"A": "x", "B": "${A}${A}${A}"}]).values["B"], "xxx")

    def test_unicode_values(self) -> None:
        self.assertEqual(resolve_env([{"A": "héllo", "B": "${A} wörld"}]).values["B"], "héllo wörld")

    def test_long_name_and_underscore_names(self) -> None:
        name = "_" + "A1" * 200
        result = resolve_env([{name: "v", "_": "${" + name + "}"}])
        self.assertEqual(result.values["_"], "v")

    def test_accepts_tuple_and_ordered_mappings(self) -> None:
        result = resolve_env((OrderedDict([("A", "1")]),))
        self.assertEqual(dict(result.values), {"A": "1"})


class TestEdgeCases(unittest.TestCase):
    def test_no_layers(self) -> None:
        result = resolve_env([])
        self.assertEqual(result, Resolution({}, (), (), ()))
        self.assertTrue(result.ok)

    def test_empty_layers(self) -> None:
        self.assertEqual(dict(resolve_env([{}, {}]).values), {})

    def test_empty_value(self) -> None:
        self.assertEqual(resolve_env([{"A": ""}]).values["A"], "")

    def test_values_are_sorted(self) -> None:
        result = resolve_env([{"c": "3", "a": "1"}, {"B": "2"}])
        self.assertEqual(list(result.values), ["B", "a", "c"])

    def test_values_are_read_only(self) -> None:
        result = resolve_env([{"A": "1"}])
        with self.assertRaises(TypeError):
            result.values["A"] = "2"  # type: ignore[index]

    def test_result_is_frozen(self) -> None:
        result = resolve_env([])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.missing = ()  # type: ignore[misc]

    def test_input_layers_not_mutated(self) -> None:
        layer = {"A": "${B:-x}"}
        resolve_env([layer])
        self.assertEqual(layer, {"A": "${B:-x}"})

    def test_deterministic_regardless_of_insertion_order(self) -> None:
        first = resolve_env([{"A": "${M1}${B}", "B": "${A}", "C": "${M2}", "D": "${C}"}])
        second = resolve_env([{"D": "${C}", "C": "${M2}", "B": "${A}", "A": "${M1}${B}"}])
        self.assertEqual(first, second)
        self.assertEqual(list(first.values), list(second.values))


class TestDiagnostics(unittest.TestCase):
    def test_missing_reference(self) -> None:
        result = resolve_env([{"URL": "http://${HOST}/", "OK": "fine"}])
        self.assertEqual(result.missing, (MissingReference("URL", "HOST"),))
        self.assertEqual(result.unresolved, ("URL",))
        self.assertEqual(dict(result.values), {"OK": "fine"})
        self.assertFalse(result.ok)

    def test_all_missing_references_collected_and_sorted(self) -> None:
        result = resolve_env([{"B": "${Z}${Y}", "A": "${Y}${Y}"}])
        self.assertEqual(
            result.missing,
            (
                MissingReference("A", "Y"),
                MissingReference("B", "Y"),
                MissingReference("B", "Z"),
            ),
        )
        self.assertEqual(result.unresolved, ("A", "B"))

    def test_missing_inside_default(self) -> None:
        result = resolve_env([{"A": "${X:-${Y}}"}])
        self.assertEqual(result.missing, (MissingReference("A", "Y"),))
        self.assertEqual(result.unresolved, ("A",))

    def test_missing_propagates_to_dependents(self) -> None:
        result = resolve_env([{"A": "${NOPE}", "B": "${A}", "C": "${B:-safe}"}])
        self.assertEqual(result.missing, (MissingReference("A", "NOPE"),))
        self.assertEqual(result.unresolved, ("A", "B", "C"))

    def test_self_reference_cycle(self) -> None:
        result = resolve_env([{"A": "${A}"}])
        self.assertEqual(result.cycles, (("A",),))
        self.assertEqual(result.unresolved, ("A",))

    def test_self_reference_with_default_is_still_a_cycle(self) -> None:
        result = resolve_env([{"PATH": "${PATH:-/bin}:/opt"}])
        self.assertEqual(result.cycles, (("PATH",),))

    def test_two_key_cycle(self) -> None:
        result = resolve_env([{"B": "${A}", "A": "${B}", "C": "ok"}])
        self.assertEqual(result.cycles, (("A", "B"),))
        self.assertEqual(result.unresolved, ("A", "B"))
        self.assertEqual(dict(result.values), {"C": "ok"})

    def test_cycle_starts_at_smallest_key(self) -> None:
        result = resolve_env([{"X": "${Y}", "Y": "${Z}", "Z": "${B}", "B": "${X}"}])
        self.assertEqual(result.cycles, (("B", "X", "Y", "Z"),))

    def test_cycle_through_default(self) -> None:
        result = resolve_env([{"A": "${NOPE:-${B}}", "B": "${A}"}])
        self.assertEqual(result.cycles, (("A", "B"),))

    def test_dependent_of_cycle_is_unresolved_but_not_in_cycle(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${C}", "C": "${B}"}])
        self.assertEqual(result.cycles, (("B", "C"),))
        self.assertEqual(result.unresolved, ("A", "B", "C"))

    def test_multiple_cycles_sorted(self) -> None:
        result = resolve_env([{"Q": "${P}", "P": "${Q}", "B": "${A}", "A": "${B}"}])
        self.assertEqual(result.cycles, (("A", "B"), ("P", "Q")))

    def test_cycle_and_missing_together(self) -> None:
        result = resolve_env([{"A": "${B}${GONE}", "B": "${A}"}])
        self.assertEqual(result.cycles, (("A", "B"),))
        self.assertEqual(result.missing, (MissingReference("A", "GONE"),))


class TestInvalidInput(unittest.TestCase):
    def assert_invalid(self, layers: object, message: str) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env(layers)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_layers_must_be_sequence(self) -> None:
        for bad in (None, {"A": "1"}, "A=1", b"A=1", 5, {("A", "1")}):
            with self.subTest(bad=bad):
                self.assert_invalid(bad, "layers must be a sequence of mappings")

    def test_layer_must_be_mapping(self) -> None:
        for bad in (None, [("A", "1")], "A=1", 3):
            with self.subTest(bad=bad):
                self.assert_invalid([{}, bad], "layer 1 must be a mapping")

    def test_invalid_keys(self) -> None:
        for bad in ("", "1A", "A-B", "A B", "A\n", " A", "A.B", "é", 1, None):
            with self.subTest(bad=bad):
                self.assert_invalid([{bad: "v"}], f"layer 0 has an invalid key {bad!r}")

    def test_non_string_values(self) -> None:
        for bad in (None, 1, b"x", ["x"]):
            with self.subTest(bad=bad):
                self.assert_invalid([{"A": bad}], "layer 0 key A must have a string value")

    def test_nul_in_value(self) -> None:
        self.assert_invalid([{"A": "a\x00b"}], "layer 0 key A value contains a NUL byte")

    def test_lone_dollar(self) -> None:
        for value, offset in (("$", 0), ("a$", 1), ("$A", 0), ("x $ y", 2), ("${N:-$}", 5)):
            with self.subTest(value=value):
                self.assert_invalid([{"K": value}], f"key K: lone '$' at offset {offset}")

    def test_unterminated_reference(self) -> None:
        for value in ("${", "${A", "x${ABC"):
            with self.subTest(value=value):
                offset = value.index("$")
                self.assert_invalid(
                    [{"K": value}], f"key K: unterminated reference at offset {offset}"
                )

    def test_unterminated_default(self) -> None:
        for value in ("${A:-", "${A:-x", "${A:-${B}", "${A:-${B:-c}"):
            with self.subTest(value=value):
                self.assert_invalid([{"K": value}], "key K: unterminated default")

    def test_invalid_reference_names(self) -> None:
        for value in ("${}", "${1A}", "${:-x}", "${9}"):
            with self.subTest(value=value):
                self.assert_invalid([{"K": value}], "key K: invalid variable name at offset 0")

    def test_unsupported_operators(self) -> None:
        for value in ("${A-x}", "${A:x}", "${A:=x}", "${A }", "${A.B}"):
            with self.subTest(value=value):
                self.assert_invalid([{"K": value}], "key K: expected '}' or ':-' at offset 3")

    def test_error_does_not_leak_value(self) -> None:
        secret = "hunter2"
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env([{"TOKEN": secret + "${"}])
        self.assertNotIn(secret, str(ctx.exception))

    def test_malformed_value_rejected_even_if_overridden_later(self) -> None:
        self.assert_invalid([{"A": "$"}, {"A": "ok"}], "key A: lone '$' at offset 0")
        self.assert_invalid([{"A": "ok"}, {"A": "$"}], "key A: lone '$' at offset 0")

    def test_invalid_key_in_later_layer(self) -> None:
        self.assert_invalid([{"A": "1"}, {"B-C": "2"}], "layer 1 has an invalid key 'B-C'")


if __name__ == "__main__":
    unittest.main()
