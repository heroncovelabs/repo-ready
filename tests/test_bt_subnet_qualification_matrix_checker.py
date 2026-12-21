import unittest

from repo_ready.bt_subnet_qualification_matrix_checker import (
    QualificationCell,
    check_qualification_matrix,
)


def cell(cell_id, reqs, vis="public repo", active=True):
    return {
        "cell_id": cell_id,
        "requirements": reqs,
        "repo_visibility": vis,
        "active": active,
    }


class TestChecker(unittest.TestCase):
    def test_qualified(self) -> None:
        r = check_qualification_matrix(
            {"Python": ["3.12.1"], "node": "v20"},
            [cell("a", {"python": "3.12", "NODE": 20})],
        )
        self.assertTrue(r.ok)
        self.assertEqual(r.qualified, ("a",))

    def test_missing_sorted(self) -> None:
        r = check_qualification_matrix(
            {"python": "3.11"},
            [cell("a", {"python": "3.12", "go": "1", "bun": "*"}, "private repo")],
        )
        self.assertFalse(r.ok)
        self.assertEqual(r.results[0].missing, ("bun", "go", "python"))
        self.assertEqual(r.results[0].repo_visibility, "private repo")

    def test_prefix_is_not_substring(self) -> None:
        r = check_qualification_matrix({"python": "3.120"}, [cell("a", {"python": "3.12"})])
        self.assertEqual(r.unqualified, ("a",))

    def test_wildcard(self) -> None:
        r = check_qualification_matrix({"go": "1.22"}, [cell("a", {"go": "*"})])
        self.assertTrue(r.ok)

    def test_inactive_skipped(self) -> None:
        r = check_qualification_matrix({}, [cell("a", {"go": "1"}, active=False)])
        self.assertEqual(r.skipped, ("a",))
        self.assertEqual(r.results, ())
        self.assertTrue(r.ok)

    def test_dataclass_cell_and_order(self) -> None:
        cells = [QualificationCell("z", {"go": "1"}), QualificationCell("b", {"go": "2"})]
        r = check_qualification_matrix({"go": ["1.1"]}, cells)
        self.assertEqual([x.cell_id for x in r.results], ["z", "b"])
        self.assertEqual(r.qualified, ("z",))
        self.assertEqual(r.unqualified, ("b",))

    def test_invalid_inputs(self) -> None:
        bad = [
            ("x", [cell("a", {})]),
            ({"go": "1"}, [cell("", {})]),
            ({"go": "1"}, [cell("a", {}), cell("a", {})]),
            ({"go": "1"}, [cell("a", {}, "secret")]),
            ({"go": "1"}, [cell("a", {}, active="yes")]),
            ({"go": "1"}, [cell("a", {"go": True})]),
            ({"go": ""}, []),
            ({"": "1"}, []),
            ({"go": {"a": 1}}, []),
            ({"go": "1"}, ["nope"]),
            ({"go": "1"}, [cell("a", None)]),
        ]
        for declared, cells in bad:
            with self.subTest(declared=declared, cells=cells):
                with self.assertRaises(ValueError):
                    check_qualification_matrix(declared, cells)

    def test_deterministic(self) -> None:
        args = ({"go": ["1", "2"]}, [cell("a", {"go": "2"})])
        self.assertEqual(check_qualification_matrix(*args), check_qualification_matrix(*args))


if __name__ == "__main__":
    unittest.main()
