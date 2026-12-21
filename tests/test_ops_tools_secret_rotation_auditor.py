import unittest
from datetime import date, datetime

from repo_ready.ops_tools_secret_rotation_auditor import (
    DEFAULT_POLICIES,
    STATUSES,
    RotationPolicy,
    RotationReport,
    SecretAgeFinding,
    audit_secret_rotation,
    render_rotation_markdown,
)

AS_OF = date(2026, 6, 30)
SECRET_VALUE = "hunter2"


def _record(name: str, policy: str, last_rotated: object, **extra: object) -> dict[str, object]:
    return {"name": name, "policy": policy, "last_rotated": last_rotated, **extra}


def _statuses(report: RotationReport) -> list[tuple[str, str, int]]:
    return [(f.name, f.status, f.days_remaining) for f in report.findings]


class TestRotationPolicy(unittest.TestCase):
    def test_default_policies(self) -> None:
        self.assertEqual(sorted(DEFAULT_POLICIES), ["private repo", "public repo"])
        self.assertEqual(DEFAULT_POLICIES["public repo"].max_age_days, 30)
        self.assertEqual(DEFAULT_POLICIES["private repo"].max_age_days, 90)

    def test_invalid_policies_rejected(self) -> None:
        for kwargs in (
            {"name": "", "max_age_days": 30},
            {"name": "  ", "max_age_days": 30},
            {"name": "public repo", "max_age_days": 0},
            {"name": "public repo", "max_age_days": -5},
            {"name": "public repo", "max_age_days": True},
            {"name": "public repo", "max_age_days": 30.0},
            {"name": "public repo", "max_age_days": 30, "warn_within_days": -1},
            {"name": "public repo", "max_age_days": 30, "warn_within_days": 30},
            {"name": "public repo", "max_age_days": 30, "warn_within_days": False},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RotationPolicy(**kwargs)  # type: ignore[arg-type]


class TestAuditSecretRotation(unittest.TestCase):
    def test_classifies_and_sorts_by_urgency(self) -> None:
        report = audit_secret_rotation(
            [
                _record("FRESH_TOKEN", "public repo", "2026-06-20"),
                _record("STALE_KEY", "private repo", "2026-03-01"),
                _record("WARN_TOKEN", "public repo", date(2026, 6, 5)),
                _record("OLD_TOKEN", "public repo", "2026-05-01"),
            ],
            as_of=AS_OF,
        )
        self.assertEqual(
            _statuses(report),
            [
                ("STALE_KEY", "overdue", -31),
                ("OLD_TOKEN", "overdue", -30),
                ("WARN_TOKEN", "due_soon", 5),
                ("FRESH_TOKEN", "current", 20),
            ],
        )
        self.assertEqual(report.counts, {"overdue": 2, "due_soon": 1, "current": 1})
        self.assertFalse(report.ok)

    def test_boundaries(self) -> None:
        report = audit_secret_rotation(
            [
                _record("AT_LIMIT", "public repo", "2026-05-31"),
                _record("ONE_OVER", "public repo", "2026-05-30"),
                _record("AT_WARN_EDGE", "public repo", "2026-06-07"),
                _record("BEFORE_WARN", "public repo", "2026-06-08"),
                _record("TODAY", "private repo", AS_OF),
            ],
            as_of=AS_OF,
        )
        self.assertEqual(
            _statuses(report),
            [
                ("ONE_OVER", "overdue", -1),
                ("AT_LIMIT", "due_soon", 0),
                ("AT_WARN_EDGE", "due_soon", 7),
                ("BEFORE_WARN", "current", 8),
                ("TODAY", "current", 90),
            ],
        )

    def test_equal_urgency_sorted_by_name(self) -> None:
        report = audit_secret_rotation(
            [_record("B_TOKEN", "public repo", "2026-06-20"), _record("A_TOKEN", "public repo", "2026-06-20")],
            as_of=AS_OF,
        )
        self.assertEqual([f.name for f in report.findings], ["A_TOKEN", "B_TOKEN"])

    def test_finding_fields_and_message(self) -> None:
        report = audit_secret_rotation([_record(" DEPLOY_KEY ", "private repo", "2026-03-01")], as_of=AS_OF)
        finding = report.findings[0]
        self.assertIsInstance(finding, SecretAgeFinding)
        self.assertEqual(
            finding.to_dict(),
            {
                "name": "DEPLOY_KEY",
                "policy": "private repo",
                "last_rotated": "2026-03-01",
                "age_days": 121,
                "max_age_days": 90,
                "days_remaining": -31,
                "status": "overdue",
                "message": "DEPLOY_KEY (private repo policy, 90-day limit) is 121 day(s) old "
                "and is 31 day(s) past its rotation deadline",
            },
        )

    def test_custom_policies(self) -> None:
        policies = {"graded ci": RotationPolicy("graded ci", max_age_days=7, warn_within_days=2)}
        report = audit_secret_rotation(
            [_record("CI_TOKEN", "graded ci", "2026-06-24")], as_of=AS_OF, policies=policies
        )
        self.assertEqual(_statuses(report), [("CI_TOKEN", "due_soon", 1)])
        with self.assertRaises(ValueError):
            audit_secret_rotation([_record("CI_TOKEN", "public repo", "2026-06-24")], as_of=AS_OF, policies=policies)

    def test_datetime_inputs_truncated_to_date(self) -> None:
        report = audit_secret_rotation(
            [_record("TOKEN", "public repo", datetime(2026, 6, 20, 23, 59))],
            as_of=datetime(2026, 6, 30, 0, 1),
        )
        self.assertEqual(report.as_of, AS_OF)
        self.assertEqual(report.findings[0].age_days, 10)

    def test_empty_input_and_generator(self) -> None:
        report = audit_secret_rotation([], as_of=AS_OF)
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)
        self.assertEqual(
            report.to_dict(),
            {
                "as_of": "2026-06-30",
                "findings": [],
                "summary": {"secrets": 0, "overdue": 0, "due_soon": 0, "current": 0, "ok": True},
            },
        )
        generated = audit_secret_rotation((r for r in [_record("T", "public repo", "2026-06-29")]), as_of=AS_OF)
        self.assertEqual(len(generated.findings), 1)

    def test_due_soon_alone_keeps_report_ok(self) -> None:
        report = audit_secret_rotation([_record("T", "public repo", "2026-06-05")], as_of=AS_OF)
        self.assertTrue(report.ok)
        self.assertEqual(
            report.to_dict()["summary"],
            {"secrets": 1, "overdue": 0, "due_soon": 1, "current": 0, "ok": True},
        )

    def test_deterministic(self) -> None:
        records = [
            _record("A", "public repo", "2026-05-01"),
            _record("B", "private repo", "2026-06-01"),
            _record("C", "public repo", "2026-06-25"),
        ]
        first = audit_secret_rotation(records, as_of=AS_OF)
        second = audit_secret_rotation(list(reversed(records)), as_of=AS_OF)
        self.assertEqual(first, second)
        self.assertEqual(render_rotation_markdown(first), render_rotation_markdown(second))

    def test_invalid_top_level_arguments(self) -> None:
        for secrets in (None, 5, "name", b"name", {"name": "T"}):
            with self.subTest(secrets=secrets), self.assertRaises(TypeError):
                audit_secret_rotation(secrets, as_of=AS_OF)  # type: ignore[arg-type]
        for as_of in (None, "2026-06-30", 20260630):
            with self.subTest(as_of=as_of), self.assertRaises(TypeError):
                audit_secret_rotation([], as_of=as_of)  # type: ignore[arg-type]
        for policies in ([], {"public repo": 30}):
            with self.subTest(policies=policies), self.assertRaises(TypeError):
                audit_secret_rotation([], as_of=AS_OF, policies=policies)  # type: ignore[arg-type]

    def test_invalid_records(self) -> None:
        with self.assertRaises(TypeError):
            audit_secret_rotation([["T", "public repo", "2026-06-01"]], as_of=AS_OF)  # type: ignore[list-item]
        for record in (
            {"policy": "public repo", "last_rotated": "2026-06-01"},
            _record("", "public repo", "2026-06-01"),
            _record(42, "public repo", "2026-06-01"),  # type: ignore[arg-type]
            _record("T", "unknown", "2026-06-01"),
            _record("T", None, "2026-06-01"),  # type: ignore[arg-type]
            {"name": "T", "policy": "public repo"},
            _record("T", "public repo", "2026-13-01"),
            _record("T", "public repo", "yesterday"),
            _record("T", "public repo", 20260601),
            _record("T", "public repo", "2026-07-01"),
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                audit_secret_rotation([record], as_of=AS_OF)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit_secret_rotation(
                [_record("T", "public repo", "2026-06-01"), _record(" T", "private repo", "2026-06-01")],
                as_of=AS_OF,
            )


class TestSecretValuesNeverRetained(unittest.TestCase):
    def test_value_fields_are_ignored_everywhere(self) -> None:
        record = _record("DB_PASSWORD", "private repo", "2026-06-01", value=SECRET_VALUE, secret=SECRET_VALUE)
        report = audit_secret_rotation([record], as_of=AS_OF)
        for text in (repr(report), str(report.to_dict()), render_rotation_markdown(report)):
            self.assertNotIn(SECRET_VALUE, text)

    def test_error_messages_do_not_echo_values(self) -> None:
        for record in (
            _record("", "private repo", "2026-06-01", value=SECRET_VALUE),
            _record("T", "private repo", "not-a-date", value=SECRET_VALUE),
            _record("T", "private repo", "2027-01-01", value=SECRET_VALUE),
        ):
            with self.subTest(record=record["last_rotated"]), self.assertRaises(ValueError) as caught:
                audit_secret_rotation([record], as_of=AS_OF)
            self.assertNotIn(SECRET_VALUE, str(caught.exception))
            self.assertIn("secret record 0", str(caught.exception))


class TestRenderRotationMarkdown(unittest.TestCase):
    def test_renders_table_and_signature(self) -> None:
        report = audit_secret_rotation(
            [_record("DEPLOY_TOKEN", "public repo", "2026-05-01"), _record("API_KEY", "private repo", "2026-06-01")],
            as_of=AS_OF,
        )
        self.assertEqual(
            render_rotation_markdown(report),
            "## Secret rotation audit (2026-06-30)\n"
            "\n"
            "2 secret(s): 1 overdue, 0 due soon, 1 current.\n"
            "\n"
            "| Secret | Policy | Last rotated | Age (days) | Days remaining | Status |\n"
            "| --- | --- | --- | --- | --- | --- |\n"
            "| `DEPLOY_TOKEN` | public repo | 2026-05-01 | 60 | -30 | overdue |\n"
            "| `API_KEY` | private repo | 2026-06-01 | 29 | 61 | current |\n"
            "\n"
            "_The Ormas team_\n",
        )

    def test_empty_report(self) -> None:
        text = render_rotation_markdown(audit_secret_rotation([], as_of=AS_OF))
        self.assertIn("0 secret(s): 0 overdue, 0 due soon, 0 current.", text)
        self.assertNotIn("| Secret |", text)
        self.assertTrue(text.endswith("_The Ormas team_\n"))

    def test_statuses_constant(self) -> None:
        self.assertEqual(STATUSES, ("overdue", "due_soon", "current"))


if __name__ == "__main__":
    unittest.main()
