import unittest

from repo_ready.d28d_tar_manifest_104 import (
    TarBudget,
    TarManifestError,
    TarMember,
    assert_valid_manifest,
    parse_member,
    validate_manifest,
)


def codes(records, budget=None) -> list[tuple[str, str]]:
    return [(v.path, v.code) for v in validate_manifest(records, budget).violations]


class TestHappyPath(unittest.TestCase):
    def test_normalizes_and_sorts(self) -> None:
        records = [
            {"path": "./pkg/b.py", "size": 3},
            TarMember("pkg//a.py", 2),
            {"path": "pkg/", "type": "dir"},
            "README",
        ]
        report = assert_valid_manifest(records)
        self.assertEqual([m.path for m in report.members], ["README", "pkg", "pkg/a.py", "pkg/b.py"])
        self.assertEqual((report.member_count, report.total_bytes), (4, 5))
        self.assertEqual(report, validate_manifest(reversed(records)))

    def test_empty(self) -> None:
        report = validate_manifest([], TarBudget(0, 0, 0))
        self.assertTrue(report.ok)
        self.assertEqual((report.members, report.member_count, report.total_bytes), ((), 0, 0))


class TestViolations(unittest.TestCase):
    def test_traversal(self) -> None:
        for path in ("../x", "a/../../x", "a\\..\\x", "/etc/x", "\\x", "C:/x", "C:x", "./C:/x", ".", "./"):
            with self.subTest(path=path):
                self.assertEqual(codes([path]), [(path, "traversal")])

    def test_lookalikes_are_accepted(self) -> None:
        for path in ("..a", "a..", "...", "a/..b/c", "ab:c", "dir/c:d", " a"):
            with self.subTest(path=path):
                self.assertEqual(codes([path]), [])

    def test_root_directory_is_accepted(self) -> None:
        self.assertEqual(codes([TarMember("./", type="dir")]), [])

    def test_links(self) -> None:
        records = [TarMember("s", type="symlink"), TarMember("h", type="hardlink")]
        self.assertEqual(codes(records), [("h", "hardlink"), ("s", "symlink")])
        self.assertEqual(validate_manifest(records).members, ())

    def test_duplicates_after_normalization(self) -> None:
        records = ["a/b", "./a//b", "a\\b", "A/b"]
        report = validate_manifest(records)
        self.assertEqual(codes(records), [("a/b", "duplicate")])
        self.assertEqual(report.violations[0].message, "path appears 3 times")
        self.assertEqual([m.path for m in report.members], ["A/b"])

    def test_budget_boundaries(self) -> None:
        records = [TarMember("a", 5), TarMember("b", 5)]
        self.assertEqual(codes(records, TarBudget(2, 5, 10)), [])
        self.assertEqual(codes(records, TarBudget(1, 5, 10)), [("", "member_count")])
        self.assertEqual(codes(records, TarBudget(2, 5, 9)), [("", "total_size")])
        self.assertEqual(codes(records, TarBudget(2, 4, 10)), [("a", "file_size"), ("b", "file_size")])

    def test_assert_raises_with_details(self) -> None:
        with self.assertRaisesRegex(TarManifestError, "traversal: '../x'"):
            assert_valid_manifest(["../x"])


class TestInvalidInput(unittest.TestCase):
    def test_malformed_records(self) -> None:
        bad = [
            "",
            "a\0b",
            None,
            b"a",
            ["a"],
            {},
            {"size": 1},
            {"path": "a"},
            {"path": 1, "size": 0},
            {"path": "a", "size": -1},
            {"path": "a", "size": 1.0},
            {"path": "a", "size": True},
            {"path": "a", "size": "1"},
            {"path": "a", "size": None},
            {"path": "a", "size": 0, "type": "fifo"},
            {"path": "a", "size": 0, "type": None},
            {"path": "a", "size": 0, "mode": 1},
            {"path": "a", "size": 1, "type": "dir"},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(TarManifestError):
                parse_member(record)

    def test_bad_containers_and_budgets(self) -> None:
        for records in ("a", b"a", {"path": "a"}, None, 1):
            with self.subTest(records=records), self.assertRaises(TarManifestError):
                validate_manifest(records)
        with self.assertRaises(TarManifestError):
            validate_manifest([], {"max_members": 1})
        for value in (-1, 1.5, True, None):
            for name in ("max_members", "max_file_bytes", "max_total_bytes"):
                with self.subTest(name=name, value=value), self.assertRaises(TarManifestError):
                    TarBudget(**{name: value})


if __name__ == "__main__":
    unittest.main()
