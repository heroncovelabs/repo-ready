import dataclasses
import textwrap
import unittest

from repo_ready.manifest_diff import (
    PackageChange,
    diff_package_locks,
    diff_requirements_locks,
)

HASH = "--hash=sha256:" + "a" * 64


def lock(text: str) -> str:
    return textwrap.dedent(text)


class TestPackageChange(unittest.TestCase):
    def test_is_frozen(self) -> None:
        change = PackageChange("a", "added", None, "1.0")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            change.kind = "removed"  # type: ignore[misc]


class TestRequirementsLocks(unittest.TestCase):
    def test_classifies_all_change_kinds(self) -> None:
        before = lock(
            f"""\
            # header comment
            alpha==1.0.0 {HASH}
            beta==1.2.3
            gamma==1.2.3
            delta==2.0.0
            removed-pkg==0.1
            same==3.3.3
            """
        )
        after = lock(
            """\
            alpha==2.0.0
            beta==1.3.0
            gamma==1.2.4
            delta==2.0.0
            same==3.3.3
            new-pkg==0.0.1
            """
        )
        self.assertEqual(
            diff_requirements_locks(before, after),
            [
                PackageChange("alpha", "major", "1.0.0", "2.0.0"),
                PackageChange("beta", "minor", "1.2.3", "1.3.0"),
                PackageChange("gamma", "patch", "1.2.3", "1.2.4"),
                PackageChange("new-pkg", "added", None, "0.0.1"),
                PackageChange("removed-pkg", "removed", "0.1", None),
            ],
        )

    def test_identical_and_empty_inputs(self) -> None:
        text = "a==1.0\n"
        self.assertEqual(diff_requirements_locks(text, text), [])
        self.assertEqual(diff_requirements_locks("", ""), [])
        self.assertEqual(
            diff_requirements_locks("", text), [PackageChange("a", "added", None, "1.0")]
        )
        self.assertEqual(
            diff_requirements_locks(text, ""), [PackageChange("a", "removed", "1.0", None)]
        )

    def test_names_are_normalized_and_extras_ignored(self) -> None:
        before = "Foo_Bar==1.0\nrequests[socks]==2.31.0\n"
        after = "foo.bar==1.1\nRequests==2.31.0\n"
        self.assertEqual(
            diff_requirements_locks(before, after),
            [PackageChange("foo-bar", "minor", "1.0", "1.1")],
        )

    def test_continuations_markers_and_options(self) -> None:
        before = lock(
            f"""\
            --index-url https://user:s3cret@pypi.internal/simple
            -r other.txt
            pkg==1.0.0 \\
                {HASH}
            marked==1.0 ; python_version < "3.12"
            """
        )
        after = lock(
            f"""\
            --index-url https://user:s3cret@pypi.internal/simple
            pkg==1.0.1 \\
                {HASH}
            marked===1.1  # trailing comment
            """
        )
        self.assertEqual(
            diff_requirements_locks(before, after),
            [
                PackageChange("marked", "minor", "1.0", "1.1"),
                PackageChange("pkg", "patch", "1.0.0", "1.0.1"),
            ],
        )

    def test_crlf_line_endings(self) -> None:
        self.assertEqual(
            diff_requirements_locks("a==1.0 \\\r\n  --hash=x\r\n", "a==2.0\r\n"),
            [PackageChange("a", "major", "1.0", "2.0")],
        )

    def test_unpinned_url_and_malformed_lines_are_skipped(self) -> None:
        before = lock(
            """\
            loose>=1.0
            private @ git+https://token:abc@github.com/org/private.git
            ==1.0
            garbage line !!
            broken==
            """
        )
        after = "loose==1.0\nleaky==https://token@host/pkg.tar.gz\n"
        self.assertEqual(
            diff_requirements_locks(before, after),
            [PackageChange("loose", "added", None, "1.0")],
        )

    def test_secrets_never_reach_output(self) -> None:
        after = "--extra-index-url https://user:hunter2@host/simple\nleaky==https://hunter2@x\n"
        self.assertNotIn("hunter2", repr(diff_requirements_locks("", after)))

    def test_last_duplicate_pin_wins(self) -> None:
        self.assertEqual(
            diff_requirements_locks("a==1.0\n", "a==1.0\na==1.0.5\n"),
            [PackageChange("a", "patch", "1.0", "1.0.5")],
        )

    def test_version_classification_boundaries(self) -> None:
        cases = [
            ("1", "1.1", "minor"),
            ("1.0", "1.0.0.1", "patch"),
            ("1.2.3", "1.2.3rc1", "patch"),
            ("1.2.3", "1.2.3+local", "patch"),
            ("2.0.0", "1.9.9", "major"),
            ("1.5.0", "1.4.9", "minor"),
            ("1!1.0", "2!1.0", "major"),
            ("2024.1.1", "2024.1.2", "patch"),
            ("v1.0.0", "1.0.1", "patch"),
        ]
        for old, new, kind in cases:
            with self.subTest(old=old, new=new):
                self.assertEqual(
                    diff_requirements_locks(f"p=={old}\n", f"p=={new}\n"),
                    [PackageChange("p", kind, old, new)],  # type: ignore[arg-type]
                )

    def test_output_is_sorted_and_deterministic(self) -> None:
        before = "zeta==1.0\nalpha==1.0\nmid==1.0\n"
        after = "mid==2.0\nzeta==1.1\nbeta==0.1\n"
        first = diff_requirements_locks(before, after)
        self.assertEqual([c.name for c in first], ["alpha", "beta", "mid", "zeta"])
        reordered = "beta==0.1\nzeta==1.1\nmid==2.0\n"
        self.assertEqual(diff_requirements_locks(before, reordered), first)
        self.assertEqual(diff_requirements_locks(before, after), first)

    def test_non_string_input_is_treated_as_empty(self) -> None:
        changes = diff_requirements_locks(None, "a==1\n")  # type: ignore[arg-type]
        self.assertEqual(changes, [PackageChange("a", "added", None, "1")])


class TestPackageLocks(unittest.TestCase):
    @staticmethod
    def v3(**packages: str) -> dict:
        entries: dict = {"": {"name": "app", "version": "0.0.0"}}
        for path, version in packages.items():
            entries["node_modules/" + path.replace("__", "/")] = {"version": version}
        return {"lockfileVersion": 3, "packages": entries}

    def test_classifies_all_change_kinds(self) -> None:
        before = self.v3(react="17.0.2", lodash="4.17.20", chalk="4.1.0", gone="1.0.0", same="1.0.0")
        after = self.v3(react="18.0.0", lodash="4.17.21", chalk="4.2.0", fresh="0.1.0", same="1.0.0")
        self.assertEqual(
            diff_package_locks(before, after),
            [
                PackageChange("chalk", "minor", "4.1.0", "4.2.0"),
                PackageChange("fresh", "added", None, "0.1.0"),
                PackageChange("gone", "removed", "1.0.0", None),
                PackageChange("lodash", "patch", "4.17.20", "4.17.21"),
                PackageChange("react", "major", "17.0.2", "18.0.0"),
            ],
        )

    def test_scoped_and_nested_packages(self) -> None:
        before = {
            "packages": {
                "node_modules/@scope/pkg": {"version": "1.0.0"},
                "node_modules/a/node_modules/b": {"version": "1.0.0"},
                "node_modules/b": {"version": "2.0.0"},
            }
        }
        after = {
            "packages": {
                "node_modules/@scope/pkg": {"version": "1.0.1"},
                "node_modules/a/node_modules/b": {"version": "1.1.0"},
                "node_modules/b": {"version": "2.0.0"},
            }
        }
        self.assertEqual(
            diff_package_locks(before, after),
            [
                PackageChange("@scope/pkg", "patch", "1.0.0", "1.0.1"),
                PackageChange("a/node_modules/b", "minor", "1.0.0", "1.1.0"),
            ],
        )

    def test_root_workspaces_links_and_malformed_entries_are_skipped(self) -> None:
        after = {
            "packages": {
                "": {"version": "9.9.9"},
                "packages/app": {"version": "1.0.0"},
                "node_modules/app": {"resolved": "packages/app", "link": True},
                "node_modules/noversion": {},
                "node_modules/badversion": {"version": 3},
                "node_modules/notmapping": "1.0.0",
                "node_modules/git": {
                    "version": "git+https://token:s3cret@github.com/o/r.git#abc",
                },
                "node_modules/ok": {
                    "version": "1.0.0",
                    "resolved": "https://user:s3cret@registry.internal/ok.tgz",
                },
            }
        }
        changes = diff_package_locks({}, after)
        self.assertEqual(changes, [PackageChange("ok", "added", None, "1.0.0")])
        self.assertNotIn("s3cret", repr(changes))

    def test_lockfile_v1_dependencies_tree(self) -> None:
        before = {
            "lockfileVersion": 1,
            "dependencies": {
                "a": {"version": "1.0.0", "dependencies": {"b": {"version": "1.0.0"}}},
                "c": {"version": "1.0.0"},
            },
        }
        after = {
            "lockfileVersion": 1,
            "dependencies": {
                "a": {"version": "1.0.0", "dependencies": {"b": {"version": "2.0.0"}}},
            },
        }
        self.assertEqual(
            diff_package_locks(before, after),
            [
                PackageChange("a/node_modules/b", "major", "1.0.0", "2.0.0"),
                PackageChange("c", "removed", "1.0.0", None),
            ],
        )

    def test_packages_map_takes_precedence_over_dependencies(self) -> None:
        after = {
            "packages": {"node_modules/x": {"version": "1.0.0"}},
            "dependencies": {"y": {"version": "1.0.0"}},
        }
        self.assertEqual(
            diff_package_locks({}, after), [PackageChange("x", "added", None, "1.0.0")]
        )

    def test_prerelease_and_build_suffixes(self) -> None:
        self.assertEqual(
            diff_package_locks(self.v3(x="1.0.0-beta.1"), self.v3(x="1.0.0")),
            [PackageChange("x", "patch", "1.0.0-beta.1", "1.0.0")],
        )

    def test_empty_and_malformed_documents(self) -> None:
        self.assertEqual(diff_package_locks({}, {}), [])
        self.assertEqual(diff_package_locks({"packages": []}, {"dependencies": "x"}), [])
        self.assertEqual(diff_package_locks([], None), [])  # type: ignore[arg-type]
        self.assertEqual(
            diff_package_locks({"dependencies": {"": {"version": "1.0.0"}, 1: {}}}, {}), []
        )

    def test_deterministic_regardless_of_key_order(self) -> None:
        before = self.v3(b="1.0.0", a="1.0.0")
        after_one = self.v3(c="1.0.0", a="2.0.0")
        after_two = {"packages": dict(reversed(list(after_one["packages"].items())))}
        first = diff_package_locks(before, after_one)
        self.assertEqual([c.name for c in first], ["a", "b", "c"])
        self.assertEqual(diff_package_locks(before, after_two), first)
        self.assertEqual(diff_package_locks(before, after_one), first)


if __name__ == "__main__":
    unittest.main()
