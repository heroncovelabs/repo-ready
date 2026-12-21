import unittest
from dataclasses import FrozenInstanceError

from repo_ready.ontology_utils_invariant_rule_evaluator import (
    InvariantRule,
    evaluate_invariants,
    normalize_graph,
    parse_rule,
)

GRAPH = {
    "public_repo.api": ["public_repo.core", "private_repo.secrets"],
    "public_repo.core": ["public_repo.util"],
    "public_repo.util": [],
}


class NormalizeTests(unittest.TestCase):
    def test_adds_targets_and_sorts(self) -> None:
        g = normalize_graph({"b": ["z", "a", "a"], "a": []})
        self.assertEqual(list(g), ["a", "b", "z"])
        self.assertEqual(g["b"], ("a", "z"))

    def test_strips_whitespace(self) -> None:
        self.assertEqual(normalize_graph({" a ": [" b"]}), {"a": ("b",), "b": ()})

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            normalize_graph({"": []})
        with self.assertRaises(TypeError):
            normalize_graph({1: []})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            normalize_graph({"a": "b"})
        with self.assertRaises(TypeError):
            normalize_graph([])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            normalize_graph({"a": [" "]})


class ParseRuleTests(unittest.TestCase):
    def test_defaults(self) -> None:
        r = parse_rule({"id": "r", "kind": "no_cycles"})
        self.assertEqual((r.severity, r.scope), ("error", "*"))

    def test_roundtrip_dataclass(self) -> None:
        r = InvariantRule("r", "layers", layers=("a", "b"))
        self.assertEqual(parse_rule(r), r)
        with self.assertRaises(FrozenInstanceError):
            r.id = "x"  # type: ignore[misc]

    def test_errors(self) -> None:
        bad = [
            {"kind": "no_cycles"},
            {"id": "r"},
            {"id": "r", "kind": "nope"},
            {"id": "r", "kind": "no_cycles", "severity": "fatal"},
            {"id": "r", "kind": "no_cycles", "extra": 1},
            {"id": "r", "kind": "layers"},
            {"id": "r", "kind": "forbidden_import", "allow": [["a"]]},
            {"id": "r", "kind": "forbidden_import", "allow": ["ab"]},
        ]
        for rule in bad:
            with self.subTest(rule=rule), self.assertRaises(ValueError):
                parse_rule(rule)
        with self.assertRaises(TypeError):
            parse_rule("r")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_rule({"id": "r", "kind": "layers", "layers": "abc"})


class ForbiddenImportTests(unittest.TestCase):
    RULE = {
        "id": "no-private",
        "kind": "forbidden_import",
        "source": "public_repo.*",
        "target": "private_repo.*",
    }

    def test_detects_edge(self) -> None:
        rep = evaluate_invariants(GRAPH, [self.RULE])
        self.assertFalse(rep.passed)
        self.assertEqual(len(rep.violations), 1)
        self.assertEqual(rep.violations[0].modules, ("public_repo.api", "private_repo.secrets"))

    def test_allow_exception(self) -> None:
        rule = dict(self.RULE, allow=[["public_repo.api", "private_repo.secrets"]])
        self.assertTrue(evaluate_invariants(GRAPH, [rule]).passed)

    def test_warning_still_passes(self) -> None:
        rep = evaluate_invariants(GRAPH, [dict(self.RULE, severity="warning")])
        self.assertTrue(rep.passed)
        self.assertEqual(len(rep.violations), 1)

    def test_no_match(self) -> None:
        rule = dict(self.RULE, target="other.*")
        self.assertEqual(evaluate_invariants(GRAPH, [rule]).violations, ())


class CycleTests(unittest.TestCase):
    def test_cycle_and_self_loop(self) -> None:
        g = {"a": ["b"], "b": ["c"], "c": ["a"], "d": ["d"], "e": ["a"]}
        rep = evaluate_invariants(g, [{"id": "c", "kind": "no_cycles"}])
        self.assertEqual([v.modules for v in rep.violations], [("a", "b", "c"), ("d",)])

    def test_acyclic(self) -> None:
        self.assertTrue(evaluate_invariants(GRAPH, [{"id": "c", "kind": "no_cycles"}]).passed)

    def test_scope(self) -> None:
        g = {"x.a": ["x.b"], "x.b": ["x.a"], "y.a": ["y.b"], "y.b": ["y.a"]}
        rep = evaluate_invariants(g, [{"id": "c", "kind": "no_cycles", "scope": "y.*"}])
        self.assertEqual([v.modules for v in rep.violations], [("y.a", "y.b")])

    def test_deep_chain_no_recursion_error(self) -> None:
        g = {f"m{i}": [f"m{i + 1}"] for i in range(5000)}
        self.assertTrue(evaluate_invariants(g, [{"id": "c", "kind": "no_cycles"}]).passed)


class LayerTests(unittest.TestCase):
    RULE = {"id": "layers", "kind": "layers", "layers": ["app.ui*", "app.core*", "app.db*"]}

    def test_upward_edge(self) -> None:
        g = {
            "app.ui.view": ["app.core.x"],
            "app.core.x": ["app.db.y"],
            "app.db.y": ["app.ui.view"],
        }
        rep = evaluate_invariants(g, [self.RULE])
        self.assertEqual([v.modules for v in rep.violations], [("app.db.y", "app.ui.view")])

    def test_unlayered_ignored_and_same_layer_ok(self) -> None:
        g = {"app.core.a": ["app.core.b", "other"], "other": ["app.ui.v"]}
        self.assertTrue(evaluate_invariants(g, [self.RULE]).passed)


class EvaluateTests(unittest.TestCase):
    def test_deterministic_across_input_order(self) -> None:
        rules = [
            {"id": "b", "kind": "no_cycles"},
            {"id": "a", "kind": "forbidden_import", "source": "*", "target": "z"},
        ]
        g1 = {"x": ["y", "z"], "y": ["x"]}
        g2 = {"y": ["x"], "x": ["z", "y"]}
        r1 = evaluate_invariants(g1, rules)
        r2 = evaluate_invariants(g2, list(reversed(rules)))
        self.assertEqual(r1, r2)
        self.assertEqual([v.rule_id for v in r1.violations], ["a", "b"])

    def test_empty(self) -> None:
        rep = evaluate_invariants({}, [])
        self.assertTrue(rep.passed)
        self.assertEqual(rep.to_dict(), {"passed": True, "violations": []})

    def test_to_dict(self) -> None:
        rep = evaluate_invariants(
            {"a": ["b"]}, [{"id": "f", "kind": "forbidden_import", "target": "b"}]
        )
        self.assertEqual(
            rep.to_dict(),
            {
                "passed": False,
                "violations": [
                    {
                        "rule_id": "f",
                        "modules": ["a", "b"],
                        "severity": "error",
                        "message": "a must not import b",
                    }
                ],
            },
        )

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_invariants({}, [{"id": "a", "kind": "no_cycles"}] * 2)
        with self.assertRaises(TypeError):
            evaluate_invariants({}, "rules")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_invariants({}, {"id": "a"})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
