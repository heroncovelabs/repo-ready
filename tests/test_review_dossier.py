import copy
import textwrap
import unittest

from repo_ready.review_dossier import build_review_dossier, render_dossier_markdown

PASSING = {"passed": 3, "failed": 0, "skipped": 1, "errors": 0, "total": 4}


def diff(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


MIXED_DIFF = diff(
    """
    diff --git a/src/app.py b/src/app.py
    index 1111111..2222222 100644
    --- a/src/app.py
    +++ b/src/app.py
    @@ -1,3 +1,4 @@
     keep
    -old
    +new
    +extra
     tail
    diff --git a/deploy/prod.yaml b/deploy/prod.yaml
    new file mode 100644
    --- /dev/null
    +++ b/deploy/prod.yaml
    @@ -0,0 +1,2 @@
    +replicas: 3
    +image: app
    diff --git a/old_notes.md b/old_notes.md
    deleted file mode 100644
    --- a/old_notes.md
    +++ /dev/null
    @@ -1,2 +0,0 @@
    -line one
    -line two
    """
)


class TestBuildReviewDossier(unittest.TestCase):
    def test_files_churn_and_statuses(self) -> None:
        dossier = build_review_dossier(MIXED_DIFF, PASSING)
        self.assertEqual(
            [(f["path"], f["status"], f["additions"], f["deletions"], f["churn"]) for f in dossier["files"]],
            [
                ("deploy/prod.yaml", "added", 2, 0, 2),
                ("old_notes.md", "deleted", 0, 2, 2),
                ("src/app.py", "modified", 2, 1, 3),
            ],
        )
        self.assertEqual(
            dossier["totals"], {"files": 3, "additions": 4, "deletions": 3, "churn": 7}
        )
        self.assertEqual(dossier["tests"], PASSING)

    def test_risk_flags(self) -> None:
        dossier = build_review_dossier(MIXED_DIFF, PASSING, immutable_paths=["src/app.py"])
        self.assertEqual(
            [(flag["path"], flag["code"]) for flag in dossier["risk_flags"]],
            [
                ("deploy/prod.yaml", "risk_path"),
                ("old_notes.md", "deleted_file"),
                ("src/app.py", "immutable_path"),
            ],
        )
        flags = {f["path"]: f["flags"] for f in dossier["files"]}
        self.assertEqual(flags["src/app.py"], ["immutable_path"])

    def test_immutable_directory_and_custom_prefixes(self) -> None:
        dossier = build_review_dossier(
            MIXED_DIFF,
            PASSING,
            immutable_paths=("src/", "/etc/passwd", "../escape", 42),
            risk_path_prefixes=("old_",),
        )
        flags = {f["path"]: f["flags"] for f in dossier["files"]}
        self.assertEqual(
            flags,
            {
                "deploy/prod.yaml": [],
                "old_notes.md": ["deleted_file", "risk_path"],
                "src/app.py": ["immutable_path"],
            },
        )

    def test_immutable_prefix_does_not_match_sibling_names(self) -> None:
        dossier = build_review_dossier(MIXED_DIFF, PASSING, immutable_paths=("src/ap",))
        self.assertNotIn("immutable_path", dossier["files"][2]["flags"])

    def test_rename_flags_both_sides(self) -> None:
        text = diff(
            """
            diff --git a/auth/login.py b/web/login.py
            similarity index 90%
            rename from auth/login.py
            rename to web/login.py
            --- a/auth/login.py
            +++ b/web/login.py
            @@ -1 +1 @@
            -a
            +b
            """
        )
        [entry] = build_review_dossier(text, PASSING)["files"]
        self.assertEqual(entry["path"], "web/login.py")
        self.assertEqual(entry["old_path"], "auth/login.py")
        self.assertEqual(entry["status"], "renamed")
        self.assertEqual(entry["flags"], ["risk_path"])

    def test_pure_rename_and_copy_without_hunks(self) -> None:
        text = diff(
            """
            diff --git a/a.txt b/b.txt
            similarity index 100%
            rename from a.txt
            rename to b.txt
            diff --git a/c.txt b/d.txt
            similarity index 100%
            copy from c.txt
            copy to d.txt
            """
        )
        files = build_review_dossier(text, PASSING)["files"]
        self.assertEqual(
            [(f["path"], f["old_path"], f["status"], f["churn"]) for f in files],
            [("b.txt", "a.txt", "renamed", 0), ("d.txt", "c.txt", "copied", 0)],
        )

    def test_binary_file(self) -> None:
        text = diff(
            """
            diff --git a/img/logo.png b/img/logo.png
            index 1111111..2222222 100644
            Binary files a/img/logo.png and b/img/logo.png differ
            """
        )
        [entry] = build_review_dossier(text, PASSING)["files"]
        self.assertEqual((entry["path"], entry["binary"], entry["churn"]), ("img/logo.png", True, 0))
        self.assertEqual(entry["flags"], ["binary_file"])

    def test_header_like_content_inside_hunk_is_counted(self) -> None:
        text = diff(
            """
            diff --git a/notes.md b/notes.md
            --- a/notes.md
            +++ b/notes.md
            @@ -1,2 +1,2 @@
            --- a/secret.txt
            +++ b/secret.txt
            \\ No newline at end of file
            """
        )
        dossier = build_review_dossier(text, PASSING)
        self.assertEqual(
            [(f["path"], f["additions"], f["deletions"]) for f in dossier["files"]],
            [("notes.md", 1, 1)],
        )

    def test_plain_unified_diff_without_git_headers(self) -> None:
        text = diff(
            """
            --- a/one.txt\t2024-01-01 00:00:00
            +++ b/one.txt\t2024-01-02 00:00:00
            @@ -1 +1 @@
            -x
            +y
            --- two.txt
            +++ two.txt
            @@ -1,0 +2 @@
            +z
            """
        )
        files = build_review_dossier(text, PASSING)["files"]
        self.assertEqual(
            [(f["path"], f["additions"], f["deletions"]) for f in files],
            [("one.txt", 1, 1), ("two.txt", 1, 0)],
        )

    def test_quoted_and_spaced_paths(self) -> None:
        text = diff(
            """
            diff --git "a/caf\\303\\251.txt" "b/caf\\303\\251.txt"
            --- "a/caf\\303\\251.txt"
            +++ "b/caf\\303\\251.txt"
            @@ -1 +1 @@
            -a
            +b
            diff --git a/my file.txt b/my file.txt
            old mode 100644
            new mode 100755
            """
        )
        paths = [f["path"] for f in build_review_dossier(text, PASSING)["files"]]
        self.assertEqual(paths, ["café.txt", "my file.txt"])

    def test_unsafe_paths_are_dropped(self) -> None:
        text = diff(
            """
            --- a/../../etc/passwd
            +++ b/../../etc/passwd
            @@ -1 +1 @@
            -root
            +owned
            --- /abs/path
            +++ /abs/path
            @@ -1 +1 @@
            -a
            +b
            """
        )
        dossier = build_review_dossier(text, PASSING)
        self.assertEqual(dossier["files"], [])
        self.assertEqual(dossier["totals"]["churn"], 0)

    def test_empty_and_garbage_diffs(self) -> None:
        for text in ("", "\n\n", "not a diff\n@@ garbage @@\n+++\n---\n"):
            with self.subTest(text=text):
                dossier = build_review_dossier(text, PASSING)
                self.assertEqual(dossier["files"], [])
                self.assertEqual(
                    dossier["totals"], {"files": 0, "additions": 0, "deletions": 0, "churn": 0}
                )

    def test_truncated_hunk_does_not_crash(self) -> None:
        text = diff(
            """
            --- a/x.py
            +++ b/x.py
            @@ -1,10 +1,10 @@
            -gone
            """
        )
        [entry] = build_review_dossier(text, PASSING)["files"]
        self.assertEqual((entry["additions"], entry["deletions"]), (0, 1))

    def test_duplicate_sections_are_merged(self) -> None:
        section = diff(
            """
            --- a/x.py
            +++ b/x.py
            @@ -1 +1 @@
            -a
            +b
            """
        )
        files = build_review_dossier(section + section, PASSING)["files"]
        self.assertEqual([(f["path"], f["churn"]) for f in files], [("x.py", 4)])


class TestTestCounts(unittest.TestCase):
    def test_failing_tests_are_flagged(self) -> None:
        dossier = build_review_dossier("", {"passed": 5, "failed": 2, "errors": 1})
        self.assertEqual(
            dossier["tests"],
            {"passed": 5, "failed": 2, "skipped": 0, "errors": 1, "total": 8},
        )
        self.assertEqual(
            [(flag["code"], flag["path"]) for flag in dossier["risk_flags"]],
            [("tests_failing", "")],
        )

    def test_empty_summary_is_flagged_as_no_tests(self) -> None:
        dossier = build_review_dossier("", {})
        self.assertEqual(dossier["tests"]["total"], 0)
        self.assertEqual([flag["code"] for flag in dossier["risk_flags"]], ["no_tests"])

    def test_malformed_counts_are_sanitized(self) -> None:
        summary = {
            "passed": "7",
            "failed": -3,
            "skipped": True,
            "errors": "many",
            "total": 2,
        }
        self.assertEqual(
            build_review_dossier("", summary)["tests"],
            {"passed": 7, "failed": 0, "skipped": 0, "errors": 0, "total": 7},
        )

    def test_unknown_summary_keys_are_not_leaked(self) -> None:
        secret = "ghp_" + "x" * 36
        summary = {"passed": 1, "token": secret, "env": {"API_KEY": secret}}
        text = diff(
            f"""
            --- a/config.py
            +++ b/config.py
            @@ -1 +1 @@
            -API_KEY = "old"
            +API_KEY = "{secret}"
            """
        )
        dossier = build_review_dossier(text, summary)
        self.assertNotIn(secret, repr(dossier))
        self.assertNotIn(secret, render_dossier_markdown(dossier))


class TestValidationAndDeterminism(unittest.TestCase):
    def test_type_errors(self) -> None:
        with self.assertRaises(TypeError):
            build_review_dossier(None, PASSING)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_review_dossier(b"diff", PASSING)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_review_dossier("", [("passed", 1)])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_dossier_markdown("not a dossier")  # type: ignore[arg-type]

    def test_single_string_options_are_accepted(self) -> None:
        dossier = build_review_dossier(
            MIXED_DIFF, PASSING, immutable_paths="src/app.py", risk_path_prefixes="old_"
        )
        flags = {f["path"]: f["flags"] for f in dossier["files"]}
        self.assertEqual(flags["src/app.py"], ["immutable_path"])
        self.assertEqual(flags["old_notes.md"], ["deleted_file", "risk_path"])
        self.assertEqual(flags["deploy/prod.yaml"], [])

    def test_output_is_deterministic_and_input_order_independent(self) -> None:
        sections = MIXED_DIFF.split("diff --git ")[1:]
        reordered = "".join("diff --git " + s for s in reversed(sections))
        first = build_review_dossier(MIXED_DIFF, PASSING, immutable_paths=["b", "a"])
        second = build_review_dossier(reordered, dict(reversed(PASSING.items())), immutable_paths=["a", "b"])
        self.assertEqual(first, second)
        self.assertEqual(render_dossier_markdown(first), render_dossier_markdown(second))

    def test_render_does_not_mutate_dossier(self) -> None:
        dossier = build_review_dossier(MIXED_DIFF, PASSING)
        snapshot = copy.deepcopy(dossier)
        render_dossier_markdown(dossier)
        self.assertEqual(dossier, snapshot)


class TestRenderDossierMarkdown(unittest.TestCase):
    def test_full_render(self) -> None:
        dossier = build_review_dossier(
            MIXED_DIFF, {"passed": 3, "failed": 1}, immutable_paths=["src/app.py"]
        )
        self.assertEqual(
            render_dossier_markdown(dossier),
            textwrap.dedent(
                """\
                ## Review dossier

                **3 file(s) changed**: +4 / -3 (churn 7)

                ### Changed files

                | File | Status | + | - | Flags |
                | --- | --- | --- | --- | --- |
                | `deploy/prod.yaml` | added | 2 | 0 | risk_path |
                | `old_notes.md` | deleted | 0 | 2 | deleted_file |
                | `src/app.py` | modified | 2 | 1 | immutable_path |

                ### Risk flags

                - **tests_failing**: 1 failing or erroring test(s)
                - **risk_path** `deploy/prod.yaml`: touches risk-sensitive prefix 'deploy/'
                - **deleted_file** `old_notes.md`: file deleted
                - **immutable_path** `src/app.py`: changes immutable path 'src/app.py'

                ### Tests

                | Passed | Failed | Skipped | Errors | Total |
                | --- | --- | --- | --- | --- |
                | 3 | 1 | 0 | 0 | 4 |
                """
            ),
        )

    def test_empty_dossier_renders_placeholders(self) -> None:
        markdown = render_dossier_markdown(build_review_dossier("", {"passed": 1}))
        self.assertIn("**0 file(s) changed**: +0 / -0 (churn 0)", markdown)
        self.assertIn("No files changed.", markdown)
        self.assertIn("No risk flags.", markdown)
        self.assertTrue(markdown.endswith("| 1 | 0 | 0 | 0 | 1 |\n"))

    def test_malformed_dossier_renders_without_crashing(self) -> None:
        markdown = render_dossier_markdown(
            {"files": [None, {"path": "a|b\nc", "additions": "x"}], "totals": 5, "risk_flags": "?"}
        )
        self.assertIn("| `a\\|b<br>c` |  | 0 | 0 | - |", markdown)
        self.assertIn("**1 file(s) changed**", markdown)
        self.assertIn("No risk flags.", markdown)

    def test_binary_files_render_as_binary(self) -> None:
        text = "diff --git a/x.bin b/x.bin\nBinary files a/x.bin and b/x.bin differ\n"
        markdown = render_dossier_markdown(build_review_dossier(text, PASSING))
        self.assertIn("| `x.bin` | modified | binary | binary | binary_file |", markdown)


if __name__ == "__main__":
    unittest.main()
