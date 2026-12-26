import pytest

from repo_ready.changelog_builder_d26o7c_132 import (
    next_version,
    parse_commit,
    render_changelog,
)

def test_parse_scoped_commit_and_breaking_marker() -> None:
    commit = parse_commit("feat(api)!: replace the response format")

    assert commit is not None
    assert commit.type == "feat"
    assert commit.scope == "api"
    assert commit.breaking is True
    assert commit.subject == "replace the response format"

def test_breaking_change_footer_is_detected() -> None:
    commit = parse_commit(
        "fix: change stored token format\n\n"
        "BREAKING CHANGE: old tokens are no longer accepted"
    )

    assert commit is not None
    assert commit.breaking is True

def test_non_conventional_commit_is_ignored() -> None:
    assert parse_commit("Update the documentation") is None
    assert next_version("1.2.3", ["Update the documentation"]) == "1.2.3"

def test_zero_major_version_bumps() -> None:
    assert next_version("0.4.2", ["feat: add export"]) == "0.5.0"
    assert next_version("0.4.2", ["fix: handle empty input"]) == "0.4.3"
    assert next_version("0.4.2", ["feat!: replace public interface"]) == "0.5.0"

def test_stable_version_bumps() -> None:
    assert next_version("1.2.3", ["feat: add export"]) == "1.3.0"
    assert next_version("1.2.3", ["fix: handle empty input"]) == "1.2.4"
    assert next_version("1.2.3", ["feat!: replace public interface"]) == "2.0.0"

def test_changelog_groups_are_ordered_and_deterministic() -> None:
    messages = [
        "docs: clarify setup",
        "fix(cli): handle empty input",
        "feat(api): add export",
        "feat!: replace public interface",
        "not a conventional commit",
    ]

    rendered = render_changelog(messages)

    assert rendered == (
        "## Breaking Changes\n"
        "- replace public interface\n\n"
        "## Features\n"
        "- **api:** add export\n\n"
        "## Fixes\n"
        "- **cli:** handle empty input\n\n"
        "## Other Changes\n"
        "- clarify setup"
    )
    assert render_changelog(reversed(messages)) == rendered

def test_invalid_base_version_raises() -> None:
    with pytest.raises(ValueError):
        next_version("v1.2.3", ["fix: correct behavior"])
