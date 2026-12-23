import unittest

from repo_ready.swarm_demo_report import build_swarm_digest


def step(sid, status="accepted", cost="0.10", wall=1.5):
    return {"step_id": sid, "status": status, "cost_usd": cost, "wall_s": wall}


class TestSwarmDigest(unittest.TestCase):
    def test_all_accepted(self):
        d = build_swarm_digest("r1", 2, [step("a"), step("b", cost="0.20", wall=4)])
        self.assertEqual(d["accepted_count"], 2)
        self.assertEqual(d["failed_count"], 0)
        self.assertEqual(d["total_cost_usd"], "0.30")
        self.assertEqual(d["max_wall_s"], 4.0)
        self.assertEqual(len(d["summary_lines"]), 2)

    def test_mixed(self):
        d = build_swarm_digest("r2", 1, [step("a"), step("b", "failed", 0.3, 9)])
        self.assertEqual((d["accepted_count"], d["failed_count"]), (1, 1))
        self.assertEqual(d["total_cost_usd"], "0.40")
        self.assertIn("failed", d["summary_lines"][1])
        self.assertIn("# Swarm run r2", d["markdown"])

    def test_empty(self):
        d = build_swarm_digest("r3", 0, [])
        self.assertEqual(d["accepted_count"], 0)
        self.assertEqual(d["failed_count"], 0)
        self.assertEqual(d["total_cost_usd"], "0")
        self.assertEqual(d["max_wall_s"], 0.0)
        self.assertEqual(d["summary_lines"], [])

    def test_ordering_deterministic(self):
        a = build_swarm_digest("r", 1, [step("c"), step("a"), step("b")])
        b = build_swarm_digest("r", 1, [step("b"), step("c"), step("a")])
        self.assertEqual(a, b)
        self.assertTrue(a["summary_lines"][0].startswith("- `a`"))

    def test_invalid(self):
        bad = [
            ("", 1, []),
            ("r", -1, []),
            ("r", 1, [step("a"), step("a")]),
            ("r", 1, [step("a", status="weird")]),
            ("r", 1, [step("a", cost="x")]),
            ("r", 1, [step("a", wall=-1)]),
            ("r", 1, [{**step("a"), "extra": 1}]),
            ("r", 1, [{"step_id": "a", "status": "accepted"}]),
        ]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(ValueError):
                build_swarm_digest(*args)
        with self.assertRaises(TypeError):
            build_swarm_digest("r", 1, ["x"])


if __name__ == "__main__":
    unittest.main()
