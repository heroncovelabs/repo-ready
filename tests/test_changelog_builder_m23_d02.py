from repo_ready.changelog_builder_m23_d02 import (
    build_changelog,
    calculate_next_version,
    parse_commit,
)

def test_parses_scoped_breaking_header():
    commit = parse_commit("feat(api)!: replace endpoint")
    assert commit is not None
    assert commit.type == "feat"
    assert commit.scope == "api"
    assert commit.subject == "replace endpoint"
    assert commit.breaking is True

def test_breaking_change_footer_is_detected():
    commit = parse_commit(
        "fix(parser): handle empty input\n\n"
        "BREAKING CHANGE: callers must pass text"
    )
    assert commit is not None
    assert commit.breaking is True

def test_non_conventional_commit_is_ignored():
    assert parse_commit("Updated the README") is None

def test_semver_bumps_for_regular_release():
    assert calculate_next_version("1.2.3", ["fix: correct typo"]) == "1.2.4"
    assert calculate_next_version("1.2.3", ["feat: add export"]) == "1.3.0"
    assert calculate_next_version("1.2.3", ["feat!: redesign API"]) == "2.0.0"

def test_semver_bumps_for_pre_one_release():
    assert calculate_next_version("0.4.2", ["feat: add export"]) == "0.4.3"
    assert calculate_next_version("0.4.2", ["fix: correct typo"]) == "0.4.3"
    assert calculate_next_version("0.4.2", ["refactor!: change API"]) == "0.5.0"

def test_changelog_groups_and_orders_entries_deterministically():
    result = build_changelog(
        [
            "fix(ui): correct button",
            "feat: add export",
            "docs: explain usage",
            "refactor!: replace API",
        ]
    )
    assert result == (
        "## Breaking Changes\n\n"
        "- replace API\n\n"
        "## Features\n\n"
        "- add export\n\n"
        "## Fixes\n\n"
        "- **ui:** correct button\n\n"
        "## Other Changes\n\n"
        "- explain usage\n"
    )
