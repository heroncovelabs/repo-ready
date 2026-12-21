import itertools
import json
import unittest
from datetime import date, datetime

from repo_ready.ontology_utils_claim_provenance_verifier import (
    KIND_COMMIT,
    KIND_DECISION,
    KIND_PATH,
    Citation,
    CitationIssue,
    Claim,
    ProvenanceError,
    classify_citation,
    claims_from_records,
    verify_claims,
)

SHA_A = "a" * 40
SHA_B = "ab" + "c" * 38
SHA_256 = "0123456789abcdef" * 4


def _reason(result: Citation | CitationIssue) -> str:
    assert isinstance(result, CitationIssue), result
    return result.reason


class TestClaim(unittest.TestCase):
    def test_citations_become_tuple(self) -> None:
        claim = Claim("c1", ["src/a.py"])
        self.assertEqual(claim.citations, ("src/a.py",))

    def test_rejects_bad_claim_id(self) -> None:
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(ProvenanceError):
                Claim(bad)  # type: ignore[arg-type]

    def test_rejects_bad_citations(self) -> None:
        for bad in ("src/a.py", 5, ["ok.py", 7], [None]):
            with self.subTest(bad=bad), self.assertRaises(ProvenanceError):
                Claim("c1", bad)  # type: ignore[arg-type]


class TestClassifyCommit(unittest.TestCase):
    def test_prefixed_and_bare_shas(self) -> None:
        for raw, value in (
            ("commit:abc1234", "abc1234"),
            ("commit: ABC1234", "abc1234"),
            ("abc1234", "abc1234"),
            (SHA_A, SHA_A),
            (SHA_256, SHA_256),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(
                    classify_citation(raw), Citation(KIND_COMMIT, value, raw)
                )

    def test_malformed_prefixed_sha(self) -> None:
        for raw in ("commit:", "commit:abc12", "commit:xyz1234", "commit:" + "a" * 41):
            with self.subTest(raw=raw):
                self.assertEqual(_reason(classify_citation(raw)), "malformed_sha")

    def test_short_or_odd_length_bare_hex_is_a_path(self) -> None:
        for raw in ("abc12", "a" * 41):
            with self.subTest(raw=raw):
                self.assertEqual(classify_citation(raw).kind, KIND_PATH)  # type: ignore[union-attr]

    def test_known_commits_resolve_prefix(self) -> None:
        known = frozenset({SHA_A, SHA_B})
        self.assertEqual(
            classify_citation("commit:aaaaaaa", known_commits=known),
            Citation(KIND_COMMIT, SHA_A, "commit:aaaaaaa"),
        )
        self.assertEqual(
            _reason(classify_citation("1234567", known_commits=known)),
            "unknown_commit",
        )

    def test_ambiguous_prefix(self) -> None:
        known = frozenset({"abcdef1" + "0" * 33, "abcdef1" + "1" * 33})
        self.assertEqual(
            _reason(classify_citation("abcdef1", known_commits=known)),
            "ambiguous_commit",
        )


class TestClassifyDecision(unittest.TestCase):
    def test_valid_decision(self) -> None:
        raw = "decision:2026-03-14:adopt-graded-review"
        self.assertEqual(
            classify_citation(raw),
            Citation(KIND_DECISION, "2026-03-14:adopt-graded-review", raw),
        )

    def test_malformed_decisions(self) -> None:
        for raw in (
            "decision:",
            "decision:2026-03-14",
            "decision:2026-3-14:x",
            "decision:2026-03-14:",
            "decision:2026-03-14:has space",
            "decision:20260314:x",
        ):
            with self.subTest(raw=raw):
                self.assertEqual(_reason(classify_citation(raw)), "malformed_decision")

    def test_impossible_dates(self) -> None:
        for raw in ("decision:2026-02-30:x", "decision:2026-13-01:x", "decision:2025-02-29:x"):
            with self.subTest(raw=raw):
                self.assertEqual(_reason(classify_citation(raw)), "invalid_date")

    def test_leap_day_is_valid(self) -> None:
        self.assertIsInstance(classify_citation("decision:2024-02-29:x"), Citation)

    def test_as_of_rejects_future_records(self) -> None:
        as_of = date(2026, 6, 1)
        self.assertIsInstance(
            classify_citation("decision:2026-06-01:x", as_of=as_of), Citation
        )
        self.assertEqual(
            _reason(classify_citation("decision:2026-06-02:x", as_of=as_of)),
            "future_decision",
        )


class TestClassifyPath(unittest.TestCase):
    def test_paths_are_normalized(self) -> None:
        for raw, value in (
            ("src/repo_ready/cli.py", "src/repo_ready/cli.py"),
            ("./src//cli.py", "src/cli.py"),
            ("src\\cli.py", "src/cli.py"),
            ("  README.md  ", "README.md"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(classify_citation(raw), Citation(KIND_PATH, value, raw))

    def test_invalid_paths(self) -> None:
        for raw, reason in (
            ("", "empty"),
            ("   ", "empty"),
            ("/etc/passwd", "absolute_path"),
            ("\\abs\\file.py", "absolute_path"),
            ("C:\\repo\\file.py", "absolute_path"),
            ("../outside.py", "escapes_repo"),
            ("src/../../x.py", "escapes_repo"),
            ("src/*.py", "glob_path"),
            ("src/?.py", "glob_path"),
            ("src/[ab].py", "glob_path"),
            ("src/", "directory_path"),
            (".", "directory_path"),
            ("src/a\x00.py", "invalid_path"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(_reason(classify_citation(raw)), reason)

    def test_known_paths(self) -> None:
        known = frozenset({"src/a.py"})
        self.assertIsInstance(classify_citation("./src/a.py", known_paths=known), Citation)
        self.assertEqual(
            _reason(classify_citation("src/b.py", known_paths=known)), "unknown_path"
        )


class TestVerifyClaims(unittest.TestCase):
    def test_supported_when_any_citation_valid(self) -> None:
        report = verify_claims(
            [
                Claim("public-repo-ci", ["../bad", "src/ci.py"]),
                Claim("private-repo-lock", ["decision:2026-01-05:pin-lockfile"]),
                Claim("graded-review", [f"commit:{SHA_A[:12]}"]),
            ]
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.unsupported_claim_ids, ())
        first = report.verdicts[0]
        self.assertEqual(first.claim_id, "graded-review")

    def test_claim_without_citations_is_unsupported(self) -> None:
        report = verify_claims([Claim("orphan"), Claim("bad", ["/abs", "commit:zz"])])
        self.assertFalse(report.ok)
        self.assertEqual(report.unsupported_claim_ids, ("bad", "orphan"))
        bad = report.verdicts[0]
        self.assertEqual(
            [issue.reason for issue in bad.issues], ["absolute_path", "malformed_sha"]
        )

    def test_empty_input_is_ok(self) -> None:
        report = verify_claims([])
        self.assertTrue(report.ok)
        self.assertEqual(report.verdicts, ())

    def test_known_sets_and_as_of(self) -> None:
        report = verify_claims(
            [
                Claim("exists", ["src/a.py"]),
                Claim("missing", ["src/b.py", "commit:1234567", "decision:2027-01-01:x"]),
                Claim("resolved", [SHA_A[:7]]),
            ],
            known_paths=["./src/a.py"],
            known_commits=[SHA_A.upper(), SHA_B],
            as_of=date(2026, 12, 21),
        )
        self.assertEqual(report.unsupported_claim_ids, ("missing",))
        self.assertEqual(
            sorted(issue.reason for issue in report.verdicts[1].issues),
            ["future_decision", "unknown_commit", "unknown_path"],
        )
        self.assertEqual(report.verdicts[2].valid[0].value, SHA_A)

    def test_duplicate_citations_reported_once(self) -> None:
        report = verify_claims([Claim("c", ["src/a.py", "src/a.py", "/x", "/x"])])
        verdict = report.verdicts[0]
        self.assertEqual(len(verdict.valid), 1)
        self.assertEqual(len(verdict.issues), 1)

    def test_order_independent(self) -> None:
        claims = [
            Claim("a", ["src/a.py", "commit:abc1234"]),
            Claim("b", ["/bad", "decision:2026-01-01:x"]),
            Claim("c", []),
        ]
        expected = verify_claims(claims)
        for perm in itertools.permutations(claims):
            with self.subTest(order=[c.claim_id for c in perm]):
                self.assertEqual(verify_claims(perm), expected)
        reversed_citations = [Claim(c.claim_id, c.citations[::-1]) for c in claims]
        self.assertEqual(verify_claims(reversed_citations), expected)

    def test_invalid_inputs_raise(self) -> None:
        cases = [
            {"claims": ["not a claim"]},
            {"claims": [Claim("x"), Claim("x")]},
            {"claims": [], "known_paths": "src/a.py"},
            {"claims": [], "known_paths": [3]},
            {"claims": [], "known_paths": ["/abs"]},
            {"claims": [], "known_commits": SHA_A},
            {"claims": [], "known_commits": ["abc1234"]},
            {"claims": [], "known_commits": [None]},
            {"claims": [], "as_of": "2026-01-01"},
            {"claims": [], "as_of": datetime(2026, 1, 1)},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ProvenanceError):
                verify_claims(**kwargs)  # type: ignore[arg-type]


class TestReportOutput(unittest.TestCase):
    def setUp(self) -> None:
        self.report = verify_claims(
            [Claim("ok", ["src/a.py"]), Claim("weak", ["src/*.py"])]
        )

    def test_to_dict_is_json_serializable(self) -> None:
        data = self.report.to_dict()
        self.assertEqual(json.loads(json.dumps(data)), data)
        self.assertEqual(data["unsupported"], ["weak"])
        self.assertFalse(data["ok"])
        self.assertEqual(data["claims"], 2)

    def test_render_text(self) -> None:
        text = self.report.render_text()
        self.assertEqual(
            text,
            "Claim provenance: 1/2 claim(s) supported\n"
            "- weak: no valid source cited\n"
            "    'src/*.py': glob_path (path must name one file, not a pattern)\n"
            "-- The Ormas team",
        )
        self.assertEqual(text, self.report.render_text())


class TestClaimsFromRecords(unittest.TestCase):
    def test_builds_claims(self) -> None:
        claims = claims_from_records(
            [{"id": "c1", "sources": ["src/a.py"]}, {"id": "c2"}, {"id": "c3", "sources": None}]
        )
        self.assertEqual(claims, (Claim("c1", ("src/a.py",)), Claim("c2"), Claim("c3")))

    def test_rejects_malformed_records(self) -> None:
        for bad in (["not a mapping"], [{"sources": []}], [{"id": "c", "sources": "a.py"}]):
            with self.subTest(bad=bad), self.assertRaises(ProvenanceError):
                claims_from_records(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
