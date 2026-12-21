import unittest

from repo_ready.repo_ops_rollback_plan_verifier import (
    verify_release_manifests,
    verify_rollback_plan,
)


def good() -> dict:
    return {
        "rollback_tag": "v1.2.3",
        "health_probe_url": "https://public-repo.example.com/healthz",
        "owner_gate": {"owner": "platform-team", "required": True},
    }


class TestRollbackPlan(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(verify_rollback_plan(good()), {"ok": True, "errors": []})

    def test_valid_tag_forms(self) -> None:
        for tag in ("1.0.0", "v2.3.4-rc.1+build.5", "abcdef1", "sha256:" + "a" * 64):
            m = good()
            m["rollback_tag"] = tag
            self.assertTrue(verify_rollback_plan(m)["ok"], tag)

    def test_bad_tags(self) -> None:
        for tag in ("latest", "Main", "v1.2", "xyz", "", " v1.0.0", 5, None):
            m = good()
            m["rollback_tag"] = tag
            r = verify_rollback_plan(m)
            self.assertFalse(r["ok"], tag)
            self.assertEqual(len(r["errors"]), 1)
            self.assertTrue(r["errors"][0].startswith("rollback_tag"))

    def test_bad_urls(self) -> None:
        for url in (
            "ftp://h/x",
            "https://",
            "/healthz",
            "https://u:p@h/x",
            "https://h/a b",
            "https://h:99999/x",
            "",
            3,
            None,
        ):
            m = good()
            m["health_probe_url"] = url
            r = verify_rollback_plan(m)
            self.assertFalse(r["ok"], url)
            self.assertTrue(r["errors"][0].startswith("health_probe_url"))

    def test_bad_gates(self) -> None:
        for gate in (
            None,
            "owner",
            {},
            {"owner": "x"},
            {"owner": "x", "required": False},
            {"owner": " ", "required": True},
            {"owner": 1, "required": True},
            {"owner": "x", "required": "yes"},
        ):
            m = good()
            m["owner_gate"] = gate
            r = verify_rollback_plan(m)
            self.assertFalse(r["ok"], gate)
            self.assertTrue(r["errors"][0].startswith("owner_gate"))

    def test_non_mapping(self) -> None:
        for m in (None, [], "x", 1):
            self.assertEqual(
                verify_rollback_plan(m),
                {"ok": False, "errors": ["manifest must be a mapping"]},
            )

    def test_errors_sorted_and_deterministic(self) -> None:
        r = verify_rollback_plan({})
        self.assertEqual(r["errors"], sorted(r["errors"]))
        self.assertEqual(len(r["errors"]), 3)
        self.assertEqual(r, verify_rollback_plan({}))


class TestManifests(unittest.TestCase):
    def test_summary(self) -> None:
        bad = good()
        bad["rollback_tag"] = "latest"
        r = verify_release_manifests([good(), bad])
        self.assertEqual(r["graded"], "fail")
        self.assertEqual(r["failed_indexes"], [1])
        self.assertEqual(r["total"], 2)

    def test_all_pass_and_empty(self) -> None:
        self.assertEqual(verify_release_manifests([good()])["graded"], "pass")
        self.assertEqual(verify_release_manifests([])["graded"], "pass")

    def test_rejects_non_sequence(self) -> None:
        for v in ("abc", b"x", 5, None):
            with self.assertRaises(TypeError):
                verify_release_manifests(v)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
