"""Combine a scope audit and a timeline feed into a Guardrails summary."""
from __future__ import annotations

MAX_RECENT_EVENTS = 5


def build_guardrails_summary(scope_audit: dict, feed_lines: list[str]) -> dict:
    """Return passed/issue_count/recent_events/badges.

    ``passed`` is True only when ``scope_audit['ok'] is True``. The issue count
    is the length of ``scope_audit['issues']`` when it is a list; a failing
    audit always counts at least one issue.
    """
    if not isinstance(scope_audit, dict):
        raise TypeError("scope_audit must be a dict")
    if not isinstance(feed_lines, list):
        raise TypeError("feed_lines must be a list")
    passed = scope_audit.get("ok") is True
    issues = scope_audit.get("issues")
    count = len(issues) if isinstance(issues, (list, tuple)) else 0
    if not passed:
        count = max(count, 1)
    recent = [str(line) for line in feed_lines[-MAX_RECENT_EVENTS:]]
    badges = ["scope: ok" if passed else "scope: failing"]
    badges.append("issues: %d" % count)
    badges.append("events: %d" % len(recent))
    return {
        "passed": passed,
        "issue_count": count,
        "recent_events": recent,
        "badges": badges,
    }
