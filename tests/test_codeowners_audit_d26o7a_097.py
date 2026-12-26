from fractions import Fraction

import pytest

from repo_ready.codeowners_audit_d26o7a_097 import OwnershipReport, build_ownership_report

CONTENT = """\
# global owner
*                 @org/everyone
/src/             @org/core   # trailing comment
docs/*            @docs-team
*.md              @alice
/src/legacy/      @bob
*.log             not-an-owner
"""


def _report(content: str = CONTENT, paths=("src/a.py", "src/legacy/old.py", "docs/guide.md", "README.md", "docs/deep/x.txt", "build/out.bin")):
    return build_ownership_report(content, paths)


def test_precedence_last_match_wins():
    report = _report()
    assert report.audit.owned  # sanity
    # src/legacy/old.py matches /src/ and /src/legacy/; the later one wins
    assert report.owner_counts["@bob"] == 1
    # docs/guide.md: docs/* (line 4) then *.md (line 5) -> @alice wins
    assert "@docs-team" not in report.owner_counts
    assert report.owner_counts["@alice"] == 2  # docs/guide.md and README.md


def test_anchored_vs_unanchored_patterns():
    # "docs/*" is anchored: only direct children, not docs/deep/x.txt
    report = _report()
    assert report.owner_counts["@org/everyone"] == 2  # build/out.bin and docs/deep/x.txt
    # "*.md" is unanchored: matches at any depth
    nested = build_ownership_report("*.md @alice\n", ["a/b/c.md"])
    assert nested.owner_counts == {"@alice": 1}
    # "/src/" is anchored: does not match nested src directories
    anchored = build_ownership_report("/src/ @core\n", ["pkg/src/x.py", "src/x.py"])
    assert anchored.owner_counts == {"@core": 1}
    assert anchored.unowned == ("pkg/src/x.py",)


def test_directory_prefix_and_glob_wildcards():
    report = build_ownership_report("lib/ @team\nfile?.txt @q\n", ["lib/a/b.py", "lib/a.py", "file1.txt", "file12.txt", "other.py"])
    assert report.owner_counts == {"@q": 1, "@team": 2}
    assert report.unowned == ("file12.txt", "other.py")


def test_dead_rule_is_reported_as_shadowed():
    content = "*.py @first\n/src/x.py @second\n*.py @third\n"
    report = build_ownership_report(content, ["src/x.py"])
    shadowed = [i for i in report.issues if i.kind == "shadowed"]
    assert [i.line for i in shadowed] == [1, 2]
    assert report.owner_counts == {"@third": 1}


def test_invalid_owner_handles_reported_and_rule_skipped():
    report = _report()
    invalid = [i for i in report.issues if i.kind == "invalid-owner"]
    assert [i.line for i in invalid] == [7]
    assert "not-an-owner" in invalid[0].message
    # *.log is ignored while invalid, so the global owner still applies
    assert report.audit.owned


def test_unowned_files_and_no_owner_rule():
    report = build_ownership_report("/docs/ @docs\n/nothing/\n", ["docs/a", "nothing/a", "free.txt"])
    assert report.unowned == ("free.txt", "nothing/a")
    assert report.unowned_count == 2
    assert report.owner_counts == {"@docs": 1}
    assert report.coverage_percent == pytest.approx(33.33)
    assert not report.ok


def test_counts_are_deterministic_regardless_of_input_order():
    paths = ["b.py", "a.py", "c.md", "a.py", "dir/z.md"]
    first = build_ownership_report(CONTENT, paths)
    second = build_ownership_report(CONTENT, list(reversed(paths)))
    assert first.owner_counts == second.owner_counts
    assert list(first.owner_counts) == sorted(first.owner_counts)
    assert first.audit.owned == second.audit.owned
    assert first.coverage_percent == second.coverage_percent


def test_coverage_percent_and_empty_input():
    empty = build_ownership_report(CONTENT, [])
    assert empty.coverage_percent == 100.0
    assert empty.owner_counts == {}
    assert empty.unowned_count == 0
    full = build_ownership_report("* @all\n", ["a", "b", "c"])
    assert full.coverage_percent == 100.0
    assert full.owner_counts == {"@all": 3}
    assert full.ok
    third = build_ownership_report("a @x\n", ["a", "b", "c"])
    assert third.coverage_percent == pytest.approx(33.33)
    assert third.unowned_count == 2


def test_multiple_owners_count_for_each_and_duplicates_collapse():
    report = build_ownership_report("*.py @a @b/team\n", ["x.py", "x.py", "y.py"])
    assert report.owner_counts == {"@a": 2, "@b/team": 2}
    assert report.audit.total == 2


def test_report_is_frozen_dataclass():
    report = _report()
    assert isinstance(report, OwnershipReport)
    with pytest.raises(AttributeError):
        report.unowned_count = 0  # type: ignore[misc]
