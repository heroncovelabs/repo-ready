import unittest

from repo_ready.bot_bridge_branch_delivery_inspector import (
    DeliveryContract,
    DeliveryContractError,
    branch_problem,
    inspect_delivery,
    is_valid_sha,
    normalize_path,
    path_matches,
)

SHA_A = "a" * 40
SHA_B = "b" * 40


def contract(**kw):
    base = dict(
        allowed_paths=("src/x.py", "tests/test_x.py"),
        immutable_paths=("pyproject.toml", "tests/test_smoke.py"),
        branch="task/abc",
    )
    base.update(kw)
    return DeliveryContract(**base)


class TestHelpers(unittest.TestCase):
    def test_sha(self) -> None:
        self.assertTrue(is_valid_sha(SHA_A))
        self.assertTrue(is_valid_sha("0" * 64))
        for bad in ("A" * 40, "a" * 39, "g" * 40, "", None, 5):
            self.assertFalse(is_valid_sha(bad))

    def test_branch_problem(self) -> None:
        for ok in ("main", "task/abc-1", "feature/a.b"):
            self.assertIsNone(branch_problem(ok))
        for bad in ("", "@", "a b", "a..b", "/a", "a/", "a.", "-a", "a//b",
                    "a/.b", "a.lock", "a~1", "a^", "a:b", "a?", "a*", "a[",
                    "a\\b", "a@{b", None):
            with self.subTest(bad=bad):
                self.assertIsNotNone(branch_problem(bad))

    def test_normalize_path(self) -> None:
        self.assertEqual(normalize_path("./src//a.py"), "src/a.py")
        self.assertEqual(normalize_path("src\\a.py"), "src/a.py")
        self.assertEqual(normalize_path("./"), ".")
        for bad in ("", "  ", "/etc", "C:\\x", "../x", "a/../../x", "a\x00"):
            with self.subTest(bad=bad), self.assertRaises(DeliveryContractError):
                normalize_path(bad)

    def test_path_matches(self) -> None:
        self.assertTrue(path_matches("src", "src/a/b.py"))
        self.assertFalse(path_matches("src", "srcx/a.py"))
        self.assertTrue(path_matches(".", "anything"))
        self.assertTrue(path_matches("src/*.py", "src/a.py"))
        self.assertFalse(path_matches("src/*.py", "src/d/a.py"))
        self.assertTrue(path_matches("src/**/a.py", "src/a.py"))
        self.assertTrue(path_matches("src/**/a.py", "src/d/e/a.py"))
        self.assertFalse(path_matches("src/a.py", "src"))


class TestContract(unittest.TestCase):
    def test_normalizes_and_sorts(self) -> None:
        c = DeliveryContract(allowed_paths=("./b", "a", "a"))
        self.assertEqual(c.allowed_paths, ("a", "b"))

    def test_rejects_bad_values(self) -> None:
        with self.assertRaises(DeliveryContractError):
            DeliveryContract(allowed_paths="src")
        with self.assertRaises(DeliveryContractError):
            DeliveryContract(base_sha="abc")
        with self.assertRaises(DeliveryContractError):
            DeliveryContract(branch="")

    def test_from_mapping(self) -> None:
        c = DeliveryContract.from_mapping({"allowed_paths": ["a"], "branch": "x"})
        self.assertEqual(c.branch, "x")
        with self.assertRaises(DeliveryContractError):
            DeliveryContract.from_mapping({"bogus": 1})


class TestInspect(unittest.TestCase):
    def test_clean_delivery(self) -> None:
        r = inspect_delivery(contract(), "task/abc", SHA_A,
                             ["tests/test_x.py", "src/x.py", "src/x.py"])
        self.assertTrue(r.ok)
        self.assertEqual(r.changed_paths, ("src/x.py", "tests/test_x.py"))
        self.assertEqual(r.to_dict()["findings"], [])

    def test_branch_findings(self) -> None:
        r = inspect_delivery(contract(), "other", SHA_A, ["src/x.py"])
        self.assertEqual(r.codes(), ("branch_mismatch",))
        r = inspect_delivery(contract(branch=None, branch_prefix="task/"),
                             "feat/x", SHA_A, ["src/x.py"])
        self.assertEqual(r.codes(), ("branch_prefix_mismatch",))
        r = inspect_delivery(contract(), "bad..name", SHA_A, ["src/x.py"])
        self.assertEqual(r.codes(), ("branch_invalid",))

    def test_sha_findings(self) -> None:
        r = inspect_delivery(contract(), "task/abc", "XYZ", ["src/x.py"])
        self.assertEqual(r.codes(), ("head_sha_invalid",))
        c = contract(expected_head_sha=SHA_A, base_sha=SHA_B)
        r = inspect_delivery(c, "task/abc", SHA_B, ["src/x.py"])
        self.assertEqual(r.codes(), ("head_equals_base", "head_sha_mismatch"))
        self.assertTrue(inspect_delivery(c, "task/abc", SHA_A, ["src/x.py"]).ok)

    def test_path_findings(self) -> None:
        r = inspect_delivery(contract(), "task/abc", SHA_A,
                             ["pyproject.toml", "README.md", "src/x.py", "../x"])
        got = {(f.code, f.subject) for f in r.findings}
        self.assertEqual(got, {
            ("immutable_path_modified", "pyproject.toml"),
            ("path_not_allowed", "README.md"),
            ("path_invalid", "../x"),
        })

    def test_immutable_beats_allowed(self) -> None:
        c = contract(allowed_paths=("tests",))
        r = inspect_delivery(c, "task/abc", SHA_A, ["tests/test_smoke.py"])
        self.assertEqual(r.codes(), ("immutable_path_modified",))

    def test_empty_allowed_means_unrestricted(self) -> None:
        c = contract(allowed_paths=())
        self.assertTrue(inspect_delivery(c, "task/abc", SHA_A, ["any/f"]).ok)

    def test_no_changes(self) -> None:
        r = inspect_delivery(contract(), "task/abc", SHA_A, [])
        self.assertEqual(r.codes(), ("no_changes",))
        c = contract(require_changes=False)
        self.assertTrue(inspect_delivery(c, "task/abc", SHA_A, []).ok)

    def test_deterministic_order(self) -> None:
        a = inspect_delivery(contract(), "x", "y", ["z", "pyproject.toml"])
        b = inspect_delivery(contract(), "x", "y", ["pyproject.toml", "z"])
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
