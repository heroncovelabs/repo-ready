import math
import unittest

from repo_ready.pg_ddl_migration_cutover_checklist import (
    GATES,
    STATUSES,
    VERDICTS,
    CutoverChecklist,
    GateResult,
    evaluateCutoverChecklist,
)

HASH_A = "a1b2c3d4" * 8
HASH_B = "0f" * 32


def parity(table: str, source: object = HASH_A, target: object = HASH_A) -> dict:
    return {"table": table, "source_hash": source, "target_hash": target}


def plan(**overrides: object) -> dict:
    base = {
        "write_fence_seconds": 10,
        "parity": [parity("public.users"), parity("public.orders")],
        "rollback_target": {"reachable": True, "replication_lag_seconds": 1.0},
    }
    base.update(overrides)
    return base


def gate(result: CutoverChecklist, name: str) -> GateResult:
    return result.gates[GATES.index(name)]


class TestConstants(unittest.TestCase):
    def test_constants(self) -> None:
        self.assertEqual(GATES, ("write_fence", "parity_hash", "rollback_target"))
        self.assertEqual(STATUSES, ("pass", "warn", "fail"))
        self.assertEqual(VERDICTS, {"pass": "go", "warn": "go_with_warnings", "fail": "no_go"})


class TestHappyPath(unittest.TestCase):
    def test_healthy_plan_is_go(self) -> None:
        result = evaluateCutoverChecklist(plan())
        self.assertEqual(result.verdict, "go")
        self.assertTrue(result.ready)
        self.assertEqual([g.gate for g in result.gates], list(GATES))
        self.assertTrue(all(g.status == "pass" and g.messages == () for g in result.gates))

    def test_to_dict(self) -> None:
        result = evaluateCutoverChecklist(plan(write_fence_seconds=40))
        self.assertEqual(
            result.to_dict(),
            {
                "verdict": "no_go",
                "ready": False,
                "gates": [
                    {"gate": "write_fence", "status": "fail", "messages": ["write fence of 40s exceeds the 30s budget"]},
                    {"gate": "parity_hash", "status": "pass", "messages": []},
                    {"gate": "rollback_target", "status": "pass", "messages": []},
                ],
            },
        )

    def test_is_deterministic(self) -> None:
        first = evaluateCutoverChecklist(plan(parity=[parity("b", target=None), parity("a", target=HASH_B)]))
        second = evaluateCutoverChecklist(plan(parity=[parity("a", target=HASH_B), parity("b", target=None)]))
        self.assertEqual(first, second)


class TestWriteFence(unittest.TestCase):
    def test_at_budget_is_warning_not_failure(self) -> None:
        result = evaluateCutoverChecklist(plan(write_fence_seconds=30))
        self.assertEqual(gate(result, "write_fence").status, "warn")
        self.assertEqual(result.verdict, "go_with_warnings")
        self.assertTrue(result.ready)

    def test_warning_threshold(self) -> None:
        self.assertEqual(gate(evaluateCutoverChecklist(plan(write_fence_seconds=24)), "write_fence").status, "pass")
        warned = gate(evaluateCutoverChecklist(plan(write_fence_seconds=24.5)), "write_fence")
        self.assertEqual(warned, GateResult("write_fence", "warn", ("write fence of 24.5s uses more than 80% of the 30s budget",)))

    def test_over_budget_fails(self) -> None:
        result = evaluateCutoverChecklist(plan(write_fence_seconds=31), max_write_fence_seconds=30)
        self.assertEqual(gate(result, "write_fence").status, "fail")
        self.assertEqual(result.verdict, "no_go")

    def test_custom_budget_and_ratio(self) -> None:
        result = evaluateCutoverChecklist(plan(write_fence_seconds=55), max_write_fence_seconds=60, warn_ratio=1)
        self.assertEqual(gate(result, "write_fence").status, "pass")

    def test_zero_fence_passes(self) -> None:
        self.assertEqual(gate(evaluateCutoverChecklist(plan(write_fence_seconds=0)), "write_fence").status, "pass")


class TestParityHash(unittest.TestCase):
    def test_hash_comparison_ignores_case(self) -> None:
        result = evaluateCutoverChecklist(plan(parity=[parity("t", HASH_A.upper(), HASH_A)]))
        self.assertEqual(gate(result, "parity_hash").status, "pass")

    def test_mismatch_and_pending_fail_in_table_order(self) -> None:
        records = [parity("z_pending", target=None), parity("a_mismatch", target=HASH_B), parity("m_ok")]
        result = evaluateCutoverChecklist(plan(parity=records))
        self.assertEqual(
            gate(result, "parity_hash"),
            GateResult(
                "parity_hash",
                "fail",
                ("table 'a_mismatch' source and target hashes differ", "table 'z_pending' target hash is still pending"),
            ),
        )
        self.assertEqual(result.verdict, "no_go")

    def test_empty_parity_fails(self) -> None:
        result = evaluateCutoverChecklist(plan(parity=()))
        self.assertEqual(gate(result, "parity_hash"), GateResult("parity_hash", "fail", ("no parity hashes recorded",)))


class TestRollbackTarget(unittest.TestCase):
    def test_unreachable_fails(self) -> None:
        result = evaluateCutoverChecklist(plan(rollback_target={"reachable": False, "replication_lag_seconds": 0}))
        self.assertEqual(gate(result, "rollback_target"), GateResult("rollback_target", "fail", ("rollback target is unreachable",)))

    def test_unknown_lag_warns(self) -> None:
        for target in ({"reachable": True}, {"reachable": True, "replication_lag_seconds": None}):
            result = evaluateCutoverChecklist(plan(rollback_target=target))
            self.assertEqual(gate(result, "rollback_target").status, "warn")
            self.assertEqual(result.verdict, "go_with_warnings")

    def test_lag_thresholds(self) -> None:
        def status(lag: float) -> str:
            target = {"reachable": True, "replication_lag_seconds": lag}
            return gate(evaluateCutoverChecklist(plan(rollback_target=target)), "rollback_target").status

        self.assertEqual(status(4), "pass")
        self.assertEqual(status(4.5), "warn")
        self.assertEqual(status(5), "warn")
        self.assertEqual(status(6), "fail")

    def test_custom_lag_budget_message(self) -> None:
        target = {"reachable": True, "replication_lag_seconds": 3}
        result = evaluateCutoverChecklist(plan(rollback_target=target), max_rollback_lag_seconds=2)
        self.assertEqual(gate(result, "rollback_target").messages, ("rollback target lags 3s, over the 2s budget",))


class TestVerdict(unittest.TestCase):
    def test_failure_outranks_warning(self) -> None:
        result = evaluateCutoverChecklist(plan(write_fence_seconds=29, parity=[parity("t", target=None)]))
        self.assertEqual([g.status for g in result.gates], ["warn", "fail", "pass"])
        self.assertEqual(result.verdict, "no_go")
        self.assertFalse(result.ready)


class TestInvalidInput(unittest.TestCase):
    def test_plan_must_be_mapping(self) -> None:
        for value in (None, [], "plan"):
            with self.assertRaises(TypeError):
                evaluateCutoverChecklist(value)

    def test_bad_write_fence(self) -> None:
        for value in (None, True, "10"):
            with self.assertRaises(TypeError):
                evaluateCutoverChecklist(plan(write_fence_seconds=value))
        for value in (-1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                evaluateCutoverChecklist(plan(write_fence_seconds=value))

    def test_bad_parity_container(self) -> None:
        for value in (None, "t", {"table": "t"}):
            with self.assertRaises(TypeError):
                evaluateCutoverChecklist(plan(parity=value))
        with self.assertRaises(TypeError):
            evaluateCutoverChecklist(plan(parity=["t"]))

    def test_bad_parity_records(self) -> None:
        bad = (
            [parity("")],
            [parity("   ")],
            [{"source_hash": HASH_A, "target_hash": HASH_A}],
            [parity("t", source=None)],
            [parity("t", source="")],
            [parity("t", source="xyz")],
            [parity("t", target="not-hex")],
            [parity("t", target=123)],
            [parity("t"), parity("t")],
        )
        for records in bad:
            with self.assertRaises(ValueError, msg=repr(records)):
                evaluateCutoverChecklist(plan(parity=records))

    def test_bad_rollback_target(self) -> None:
        with self.assertRaises(TypeError):
            evaluateCutoverChecklist(plan(rollback_target=None))
        for target in ({}, {"reachable": "yes"}, {"reachable": True, "replication_lag_seconds": "1"}):
            with self.assertRaises(TypeError, msg=repr(target)):
                evaluateCutoverChecklist(plan(rollback_target=target))
        with self.assertRaises(ValueError):
            evaluateCutoverChecklist(plan(rollback_target={"reachable": True, "replication_lag_seconds": -0.5}))

    def test_bad_thresholds(self) -> None:
        for kwargs in ({"max_write_fence_seconds": 0}, {"max_rollback_lag_seconds": -1}, {"warn_ratio": 1.5}, {"warn_ratio": -0.1}):
            with self.assertRaises(ValueError, msg=repr(kwargs)):
                evaluateCutoverChecklist(plan(), **kwargs)
        with self.assertRaises(TypeError):
            evaluateCutoverChecklist(plan(), max_write_fence_seconds="30")


if __name__ == "__main__":
    unittest.main()
