from repo_ready.codeowners_audit_d25o3_184 import (
    coverage_report,
    parse_codeowners,
    resolve_owners,
)

CONTENT = """\
# comment
* @org/all
/docs/ @docs   # trailing comment
*.py @py
/src/*.py @core
"""


def owners(content, path):
    return resolve_owners(parse_codeowners(content), path)


def test_last_match_wins():
    assert owners(CONTENT, "src/a.py") == ("@core",)
    assert owners(CONTENT, "lib/a.py") == ("@py",)
    assert owners(CONTENT, "README.md") == ("@org/all",)
    assert owners(CONTENT, "docs/x/y.md") == ("@docs",)


def test_anchored_vs_unanchored():
    content = "/a.txt @root\nb.txt @any\n"
    assert owners(content, "a.txt") == ("@root",)
    assert owners(content, "sub/a.txt") == ()
    assert owners(content, "sub/b.txt") == ("@any",)


def test_dead_rule_and_invalid_owner():
    report = coverage_report("*.py @a\n*.py @b\n/x bad-owner\n", ["m.py"])
    assert [i.line for i in report.dead_rules] == [1]
    assert [i.line for i in report.invalid_owner_issues] == [3]


def test_unowned_and_counts():
    report = coverage_report(CONTENT, ["src/a.py", "lib/b.py", "c.md", "docs/d.md"])
    assert report.owner_counts == (
        ("@core", 1),
        ("@docs", 1),
        ("@org/all", 1),
        ("@py", 1),
    )
    report = coverage_report("*.py @a\n", ["a.py", "b.py", "c.md", "d.md"])
    assert report.unowned == ("c.md", "d.md")
    assert report.coverage_percent == 50.0
    assert report.owner_counts == (("@a", 2),)
