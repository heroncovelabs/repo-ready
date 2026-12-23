"""Tests for the diff hunk parser and the affected-targets engine."""

from __future__ import annotations

import pytest

from repo_ready.affected_targets_l23_b05 import (
    MAX_WEIGHT,
    AffectedTargets,
    BatchPlan,
    DependencyCycleError,
    PlanBatch,
    Target,
    TargetGraphError,
    compute_affected_targets,
    glob_match,
    plan_tests,
)
from repo_ready.diff_hunk_parser_l23_b05 import (
    DiffParseError,
    FileChange,
    Hunk,
    LineRange,
    PathTraversalError,
    parse_diff,
    validate_path,
)


def git(a: str, b: str, *lines: str) -> str:
    return "\n".join((f"diff --git a/{a} b/{b}", *lines)) + "\n"


def edit(path: str) -> str:
    return git(path, path, f"--- a/{path}", f"+++ b/{path}", "@@ -1 +1 @@", "-x", "+y")


RENAME = git("core/a.py", "app/a.py", "similarity index 100%",
             "rename from core/a.py", "rename to app/a.py")


def target(name: str, deps: tuple[str, ...] = (), weight: int = 1, command: str = "") -> Target:
    return Target(name, (f"{name}/**",), command or f"test {name}", deps, weight)


TARGETS = (target("core"), target("lib", ("core",)), target("app", ("lib",)), target("docs"))


# Parser


def test_modified_file_has_exact_line_ranges() -> None:
    text = git("f", "f", "index 1a..2b 100644", "--- a/f", "+++ b/f",
               "@@ -1,4 +1,5 @@ def x():", " a", "-b", "-c", "+B", "+C", "+D", " d",
               "@@ -10,0 +12,2 @@", "+e", "+f")
    (change,) = parse_diff(text)
    assert (change.status, change.path, change.old_path) == ("modified", "f", None)
    assert change.removed_ranges == (LineRange(2, 3),)
    assert change.added_ranges == (LineRange(2, 4), LineRange(12, 13))


def test_added_and_deleted_files() -> None:
    added = git("n", "n", "new file mode 100644", "--- /dev/null", "+++ b/n",
                "@@ -0,0 +1,2 @@", "+a", "+b", "\\ No newline at end of file")
    deleted = git("o", "o", "deleted file mode 100755", "--- a/o", "+++ /dev/null",
                  "@@ -1 +0,0 @@", "-a")
    first, second = parse_diff(added + deleted)
    assert (first.status, first.path, first.new_mode) == ("added", "n", "100644")
    assert first.added_ranges == (LineRange(1, 2),)
    assert (second.status, second.path, second.old_mode) == ("deleted", "o", "100755")
    assert second.removed_ranges == (LineRange(1, 1),)


def test_empty_files_and_mode_change() -> None:
    text = (git("e", "e", "new file mode 100644", "index 0000000..e69de29")
            + git("g", "g", "deleted file mode 100644")
            + git("m x", "m x", "old mode 100644", "new mode 100755"))
    assert [(c.status, c.path) for c in parse_diff(text)] == [
        ("added", "e"), ("deleted", "g"), ("modified", "m x")]


def test_rename_and_copy() -> None:
    (renamed,) = parse_diff(RENAME)
    assert (renamed.status, renamed.old_path, renamed.path) == ("renamed", "core/a.py", "app/a.py")
    (copied,) = parse_diff(git("s", "d", "copy from s", "copy to d"))
    assert (copied.status, copied.old_path, copied.path) == ("added", "s", "d")


def test_binary_notice_and_patch() -> None:
    notice = git("i.png", "i.png", "Binary files a/i.png and b/i.png differ")
    gone = git("j", "j", "deleted file mode 100644", "Binary files a/j and /dev/null differ")
    patch = git("k", "k", "index 1a..2b 100644", "GIT binary patch",
                "literal 1", "IcmZPo000310", "", "literal 0", "HcmV?d00001", "")
    changes = parse_diff(notice + gone + patch + edit("z"))
    assert [(c.path, c.status, c.binary) for c in changes] == [
        ("i.png", "modified", True), ("j", "deleted", True),
        ("k", "modified", True), ("z", "modified", False)]


def test_plain_diff_quoted_paths_and_crlf() -> None:
    plain = "--- old.txt\t2020-01-01\n+++ new.txt\t2020-01-02\n@@ -1 +1 @@\n-a\n+b\n"
    (change,) = parse_diff(plain)
    assert (change.status, change.old_path, change.path) == ("renamed", "old.txt", "new.txt")
    quoted = ('diff --git "a/\\303\\251\\t" "b/\\303\\251\\t"\n'
              "old mode 100644\nnew mode 100755\n")
    assert parse_diff(quoted)[0].path == "\u00e9\t"
    assert parse_diff(edit("c").replace("\n", "\r\n"))[0].path == "c"


def test_header_like_content_stays_in_hunk() -> None:
    text = git("q", "q", "--- a/q", "+++ b/q", "@@ -1 +1 @@", "--- a/../x", "+++ b/../y")
    assert [c.path for c in parse_diff(text)] == ["q"]


def test_empty_diff_is_accepted() -> None:
    assert parse_diff("") == ()


@pytest.mark.parametrize("value", [None, b"", 1])
def test_parser_rejects_wrong_types(value: object) -> None:
    with pytest.raises(TypeError):
        parse_diff(value)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        validate_path(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("text", [
    "garbage\n",
    "\n",
    "diff --git a/x b/x\n",
    "diff --git a/x b/x\nindex 1a..2b 100644\n",
    "diff --cc x\n",
    git("x", "x", "--- a/x", "+++ b/x"),
    git("x", "x", "--- a/x", "+++ b/x", "@@ -1,2 +1,2 @@", "-a", "+b"),
    git("x", "x", "--- a/x", "+++ b/x", "@@ -1 +1 @@", "-a", "+b", "+c"),
    git("x", "x", "--- a/x", "+++ b/x", "@@ -0 +1 @@", "-a", "+b"),
    git("x", "x", "--- a/x", "+++ b/x", "@@ -0,0 +0,0 @@"),
    git("x", "x", "--- a/x", "+++ b/x", "@@ -5 +5 @@", "-a", "+b", "@@ -5 +5 @@", "-a", "+b"),
    git("x", "x", "--- a/x", "+++ b/y", "@@ -1 +1 @@", "-a", "+b"),
    git("x", "y", "rename from x"),
    git("x", "y", "rename from x", "rename to z"),
    git("x", "y", "rename from x", "rename to y", "--- /dev/null", "+++ b/y",
        "@@ -0,0 +1 @@", "+a"),
    git("x", "x", "old mode 100644"),
    git("x", "x", "GIT binary patch"),
    git("x", "x", "Binary files a/x and b/x"),
    'diff --git "a/x b/x\n',
])
def test_parser_rejects_malformed_input(text: str) -> None:
    with pytest.raises(DiffParseError):
        parse_diff(text)


@pytest.mark.parametrize("text", [
    edit("../x"),
    edit("a/../../x"),
    edit("/etc/passwd"),
    "diff --git /etc/p /etc/p\nold mode 100644\nnew mode 100755\n",
    git("x", "y", "rename from x", "rename to ../y"),
    git("x", "y", "copy from /x", "copy to y"),
    "--- a/x\n+++ b/../x\n@@ -1 +1 @@\n-a\n+b\n",
    'diff --git "a/\\056\\056/x" "b/\\056\\056/x"\nold mode 100644\nnew mode 100755\n',
    "Binary files a/x and b/../x differ\n",
])
def test_parser_rejects_path_traversal(text: str) -> None:
    with pytest.raises(PathTraversalError):
        parse_diff(text)


@pytest.mark.parametrize("path", ["..", "a\\..\\b", "\\x", "C:\\x", "C:/x"])
def test_validate_path_traversal(path: str) -> None:
    with pytest.raises(PathTraversalError):
        validate_path(path)


@pytest.mark.parametrize("path", ["", "a//b", "./a", "a/", "a\0"])
def test_validate_path_malformed(path: str) -> None:
    with pytest.raises(DiffParseError):
        validate_path(path)


def test_dots_in_names_are_safe() -> None:
    assert validate_path("a..b/...") == "a..b/..."


def test_record_validation() -> None:
    assert LineRange(1, 1).end == 1
    for bad in ((0, 1), (2, 1)):
        with pytest.raises(DiffParseError):
            LineRange(*bad)
    with pytest.raises(TypeError):
        LineRange(True, 2)
    with pytest.raises(DiffParseError):
        Hunk(1, 1, 1, 1, removed=(LineRange(2, 2),))
    with pytest.raises(TypeError):
        Hunk(1, 1, 1, 1, added=[])  # type: ignore[arg-type]
    for args, kwargs in (
        (("moved", "a"), {}),
        (("renamed", "a"), {}),
        (("modified", "a", "b"), {}),
        (("modified", "a"), {"new_mode": "1"}),
        (("modified", "a", None, (Hunk(1, 1, 1, 1),), True), {}),
    ):
        with pytest.raises(DiffParseError):
            FileChange(*args, **kwargs)
    with pytest.raises(PathTraversalError):
        FileChange("modified", "../a")
    with pytest.raises(TypeError):
        FileChange("modified", "a", binary=1)  # type: ignore[arg-type]


# Globs and graph


@pytest.mark.parametrize("pattern, path, expected", [
    ("*.py", "a.py", True),
    ("*.py", "d/a.py", False),
    ("**/*.py", "a.py", True),
    ("**/*.py", "d/e/a.py", True),
    ("d/**", "d/e/f", True),
    ("d/**", "d", False),
    ("a/**/b", "a/b", True),
    ("a?c", "abc", True),
    ("a?c", "a/c", False),
    ("[a-c].txt", "b.txt", True),
    ("[!a].txt", "a.txt", False),
    ("[^a].txt", "b.txt", True),
    ("[{]", "{", True),
    ("A", "a", False),
])
def test_glob_match(pattern: str, path: str, expected: bool) -> None:
    assert glob_match(pattern, path) is expected


@pytest.mark.parametrize("pattern", ["", "a//b", "a/", "./a", "a**", "[", "[]", "[z-a]",
                                     "{a,b}", "a\\b"])
def test_glob_rejects_malformed_pattern(pattern: str) -> None:
    with pytest.raises(TargetGraphError):
        glob_match(pattern, "a")


def test_glob_rejects_unsafe_and_wrong_types() -> None:
    for pattern, path in (("/a", "a"), ("../a", "a"), ("a", "../a")):
        with pytest.raises(PathTraversalError):
            glob_match(pattern, path)
    for pattern, path in ((1, "a"), ("a", 1)):
        with pytest.raises(TypeError):
            glob_match(pattern, path)  # type: ignore[arg-type]


def test_transitive_propagation() -> None:
    result = compute_affected_targets(TARGETS, parse_diff(edit("core/x") + edit("zzz")))
    assert result == AffectedTargets(("core",), ("app", "lib"), (), ("zzz",))
    assert result.affected == ("app", "core", "lib")


def test_rename_affects_both_sides_and_copy_only_destination() -> None:
    assert compute_affected_targets(TARGETS, parse_diff(RENAME)).direct == ("app", "core")
    copy = FileChange("added", "docs/a", "core/a")
    assert compute_affected_targets(TARGETS, [copy]).affected == ("docs",)


def test_deletion_affects_owner() -> None:
    result = compute_affected_targets(TARGETS, [FileChange("deleted", "lib/a")])
    assert (result.direct, result.transitive) == (("lib",), ("app",))


@pytest.mark.parametrize("path", ["requirements.lock", "pyproject.toml",
                                  ".github/workflows/ci.yml", "package-lock.json"])
def test_root_invalidation(path: str) -> None:
    result = compute_affected_targets(TARGETS, parse_diff(edit(path)))
    assert result == AffectedTargets((), ("app", "core", "docs", "lib"), (path,), ())


def test_global_patterns_are_rooted_and_configurable() -> None:
    nested = [FileChange("modified", "docs/package.json")]
    assert compute_affected_targets(TARGETS, nested).affected == ("docs",)
    root = [FileChange("modified", "pyproject.toml")]
    assert compute_affected_targets(TARGETS, root, ()).affected == ()
    assert compute_affected_targets(TARGETS, []) == AffectedTargets()


def test_cycles_and_bad_graphs() -> None:
    with pytest.raises(DependencyCycleError) as error:
        compute_affected_targets([target("a", ("b",)), target("b", ("a",))], [])
    assert error.value.cycle == ("a", "b", "a")
    with pytest.raises(DependencyCycleError):
        compute_affected_targets([target("a", ("a",))], [])
    for targets in ([], [target("a"), target("a")], [target("a", ("nope",))]):
        with pytest.raises(TargetGraphError):
            compute_affected_targets(targets, [])


def test_compute_rejects_wrong_types() -> None:
    for targets, changes, patterns in (
        ("x", [], ()), ([1], [], ()), (TARGETS, "x", ()), (TARGETS, [1], ()),
        (TARGETS, [], "x"), (TARGETS, [], (1,)),
    ):
        with pytest.raises(TypeError):
            compute_affected_targets(targets, changes, patterns)


@pytest.mark.parametrize("kwargs, error", [
    ({"name": ""}, TargetGraphError),
    ({"name": 1}, TypeError),
    ({"patterns": ()}, TargetGraphError),
    ({"patterns": ["a"]}, TypeError),
    ({"patterns": ("../a",)}, PathTraversalError),
    ({"test_command": " "}, TargetGraphError),
    ({"test_command": "a\nb"}, TargetGraphError),
    ({"dependencies": ("a", "a")}, TargetGraphError),
    ({"weight": 0}, TargetGraphError),
    ({"weight": MAX_WEIGHT + 1}, TargetGraphError),
    ({"weight": True}, TypeError),
])
def test_target_validation(kwargs: dict, error: type[Exception]) -> None:
    valid = {"name": "t", "patterns": ("t",), "test_command": "c"}
    with pytest.raises(error):
        Target(**{**valid, **kwargs})


def test_weight_limits_are_inclusive() -> None:
    assert target("a", weight=1).weight == 1
    assert target("a", weight=MAX_WEIGHT).weight == MAX_WEIGHT


# Planning


def plan(weights: dict[str, int], capacity: int) -> BatchPlan:
    targets = [target(name, weight=weight) for name, weight in weights.items()]
    return plan_tests(targets, AffectedTargets(tuple(sorted(weights))), capacity)


def test_batching_is_minimal_and_deterministic() -> None:
    # First-fit-decreasing needs three batches here; two are possible.
    weights = {"a": 5, "b": 4, "c": 3, "d": 3, "e": 3, "f": 2}
    result = plan(weights, 10)
    assert [b.weight for b in result.batches] == [10, 10]
    assert sorted(result.commands) == [f"test {n}" for n in "abcdef"]
    assert plan(dict(reversed(list(weights.items()))), 10) == result


def test_batch_order_and_capacity_boundary() -> None:
    assert plan({"b": 2, "a": 2, "c": 3}, 4).batches == (
        PlanBatch(("a", "b"), ("test a", "test b"), 4),
        PlanBatch(("c",), ("test c",), 3),
    )


def test_shared_command_runs_once() -> None:
    targets = [target("a", weight=2, command="t"), target("b", weight=3, command="t")]
    result = plan_tests(targets, AffectedTargets(("a",), ("b",)), 3)
    assert result.batches == (PlanBatch(("a", "b"), ("t",), 3),)


def test_nothing_affected_gives_empty_plan() -> None:
    assert plan_tests(TARGETS, AffectedTargets(), 1) == BatchPlan()


def test_plan_errors() -> None:
    for affected, capacity in (
        (AffectedTargets(("nope",)), 5),
        (AffectedTargets(), 0),
        (AffectedTargets(), MAX_WEIGHT + 1),
    ):
        with pytest.raises(TargetGraphError):
            plan_tests(TARGETS, affected, capacity)
    with pytest.raises(TargetGraphError):
        plan({"a": 3}, 2)
    for affected, capacity in ((None, 5), (AffectedTargets(), 1.5)):
        with pytest.raises(TypeError):
            plan_tests(TARGETS, affected, capacity)
    assert plan_tests(TARGETS, AffectedTargets(), MAX_WEIGHT) == BatchPlan()


def test_result_record_validation() -> None:
    with pytest.raises(TargetGraphError):
        AffectedTargets(("a",), ("a",))
    with pytest.raises(PathTraversalError):
        AffectedTargets(unmatched=("../a",))
    with pytest.raises(TargetGraphError):
        PlanBatch((), (), 1)
    with pytest.raises(TypeError):
        BatchPlan([])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DependencyCycleError(("a", "b"))
    with pytest.raises(TypeError):
        DependencyCycleError("aa")  # type: ignore[arg-type]
