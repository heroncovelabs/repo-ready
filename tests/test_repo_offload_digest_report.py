import unittest

from repo_ready.repo_offload_digest_report import (
    SIGNATURE,
    ModuleCandidate,
    build_digest,
    format_digest,
    render_digest,
    tier_for,
)

C = ModuleCandidate
DATA = [
    C("a.py", "public repo", 70, 100, True),
    C("b.py", "private repo", 90, 200),
    C("c.py", "public repo", 90, 50),
    C("huge.py", "public repo", 99, 5000, True),
    {"module": "d.py", "repo_kind": "Private Repo", "readiness": 40, "lines": 10},
]


class DigestTests(unittest.TestCase):
    def test_tiers(self):
        self.assertEqual(tier_for(80), "Graded A")
        self.assertEqual(tier_for(79), "Graded B")
        self.assertEqual(tier_for(60), "Graded B")
        self.assertEqual(tier_for(59), "Graded C")

    def test_ranking_and_bounds(self):
        d = build_digest(DATA, top_n=3)
        self.assertEqual([c.module for c in d["top"]], ["c.py", "b.py", "a.py"])
        self.assertEqual((d["total"], d["eligible"], d["excluded"]), (5, 4, 1))

    def test_top_n_limits(self):
        self.assertEqual(len(build_digest(DATA, top_n=1)["top"]), 1)

    def test_max_lines(self):
        d = build_digest(DATA, max_lines=60)
        self.assertEqual([c.module for c in d["top"]], ["c.py", "d.py"])

    def test_deterministic_input_order(self):
        self.assertEqual(render_digest(DATA), render_digest(list(reversed(DATA))))

    def test_tie_break_tests_then_name(self):
        d = build_digest([C("z.py", "public repo", 50, 10, True), C("y.py", "public repo", 50, 10)])
        self.assertEqual([c.module for c in d["top"]], ["z.py", "y.py"])

    def test_mapping_normalized(self):
        d = build_digest(DATA, top_n=10)
        self.assertEqual(d["top"][-1].repo_kind, "private repo")

    def test_format_content(self):
        out = render_digest(DATA, top_n=2)
        self.assertIn("1. c.py [public repo] Graded A score 90, 50 lines, no tests", out)
        self.assertIn("2. b.py [private repo] Graded A", out)
        self.assertIn("1 too large", out)
        self.assertTrue(out.endswith(f"Signed, {SIGNATURE}\n"))
        self.assertEqual(SIGNATURE, "The Ormas team")

    def test_empty(self):
        out = format_digest(build_digest([]))
        self.assertIn("No bounded module candidates.", out)
        self.assertIn(SIGNATURE, out)

    def test_control_chars_cleaned(self):
        out = render_digest([C("a\x1b[31m\nb", "public repo", 10, 5)])
        self.assertNotIn("\x1b", out)
        self.assertEqual(out.count("\n1. "), 1)

    def test_validation(self):
        bad = [
            lambda: C("", "public repo", 1, 1),
            lambda: C("a", "other", 1, 1),
            lambda: C("a", "public repo", 101, 1),
            lambda: C("a", "public repo", 1, 0),
            lambda: C("a", "public repo", True, 1),
            lambda: build_digest([{"module": "a"}]),
            lambda: build_digest([42]),
            lambda: build_digest([], top_n=0),
            lambda: build_digest([], max_lines=0),
        ]
        for fn in bad:
            with self.assertRaises((ValueError, TypeError)):
                fn()


if __name__ == "__main__":
    unittest.main()
