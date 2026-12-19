import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.merge_without_repair_tracker import (
    ACCEPTED,
    APPROVED,
    ASSESSMENT,
    MERGED_WITHOUT_REPAIR,
    REPEAT_CAMPAIGN,
    STAGES,
    FunnelEvent,
    load_events,
    parse_jsonl,
    render_markdown,
    track_funnel,
)


def jsonl(*records: object) -> str:
    return "\n".join(json.dumps(record) for record in records) + "\n"


def rec(repo: str, campaign: str, event: str) -> dict[str, str]:
    return {"repo": repo, "campaign": campaign, "event": event}


def full_campaign(repo: str, campaign: str) -> list[dict[str, str]]:
    return [
        rec(repo, campaign, event)
        for event in ("assessment", "approved", "accepted", "merged")
    ]


def track(text: str):
    result = parse_jsonl(text)
    return track_funnel(result.events)


class TestParse(unittest.TestCase):
    def test_valid_records_are_sequenced(self) -> None:
        result = parse_jsonl(jsonl(rec("a/b", "c1", "assessment"), rec("a/b", "c1", "merged")))
        self.assertEqual(result.errors, ())
        self.assertEqual(
            result.events,
            (
                FunnelEvent("a/b", "c1", "assessment", 0),
                FunnelEvent("a/b", "c1", "merged", 1),
            ),
        )

    def test_start_seq_and_normalisation(self) -> None:
        result = parse_jsonl(
            jsonl({"repo": " a/b ", "campaign": "c1 ", "event": "Approved"}), start_seq=5
        )
        self.assertEqual(result.events, (FunnelEvent("a/b", "c1", "approved", 5),))

    def test_blank_lines_ignored(self) -> None:
        result = parse_jsonl("\n   \n" + jsonl(rec("a/b", "c1", "assessment")) + "\n")
        self.assertEqual(len(result.events), 1)
        self.assertEqual(result.errors, ())

    def test_malformed_lines_reported_and_skipped(self) -> None:
        text = "\n".join(
            [
                "{not json",
                "[1, 2]",
                json.dumps({"repo": "a/b", "event": "merged"}),
                json.dumps({"repo": "a/b", "campaign": 3, "event": "merged"}),
                json.dumps(rec("a/b", "c1", "closed")),
                json.dumps(rec("a/b", "c1", "assessment")),
            ]
        )
        result = parse_jsonl(text, source="receipts.jsonl")
        self.assertEqual(result.events, (FunnelEvent("a/b", "c1", "assessment", 0),))
        self.assertEqual(len(result.errors), 5)
        self.assertTrue(result.errors[0].startswith("receipts.jsonl:1: invalid JSON"))
        self.assertEqual(result.errors[1], "receipts.jsonl:2: record must be a JSON object")
        self.assertEqual(
            result.errors[2], "receipts.jsonl:3: missing or empty field(s): campaign"
        )
        self.assertEqual(
            result.errors[3], "receipts.jsonl:4: missing or empty field(s): campaign"
        )
        self.assertEqual(result.errors[4], "receipts.jsonl:5: unknown event 'closed'")

    def test_empty_input(self) -> None:
        result = parse_jsonl("")
        self.assertEqual(result.events, ())
        self.assertEqual(result.errors, ())


class TestLoadEvents(unittest.TestCase):
    def test_receipts_and_pr_events_share_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            receipts = Path(tmp, "receipts.jsonl")
            pr_events = Path(tmp, "pr_events.jsonl")
            receipts.write_text(
                jsonl(
                    rec("a/b", "c1", "assessment"),
                    rec("a/b", "c1", "approved"),
                    rec("a/b", "c1", "accepted"),
                ),
                encoding="utf-8",
            )
            pr_events.write_text("oops\n" + jsonl(rec("a/b", "c1", "merged")), encoding="utf-8")
            result = load_events([receipts, str(pr_events)])
        self.assertEqual([e.seq for e in result.events], [0, 1, 2, 3])
        self.assertEqual(result.events[-1].kind, "merged")
        self.assertEqual(len(result.errors), 1)
        self.assertIn("pr_events.jsonl:1: invalid JSON", result.errors[0])
        report = track_funnel(result.events)
        self.assertEqual(report.count(MERGED_WITHOUT_REPAIR), 1)


class TestTrackFunnel(unittest.TestCase):
    def test_full_funnel_with_repeat(self) -> None:
        report = track(jsonl(*full_campaign("a/b", "c1"), rec("a/b", "c2", "assessment")))
        self.assertEqual(report.count(REPEAT_CAMPAIGN), 1)
        progress = {c.campaign: c for c in report.campaigns}
        self.assertEqual(progress["c1"].stage, REPEAT_CAMPAIGN)
        self.assertFalse(progress["c1"].repaired)
        self.assertEqual(progress["c2"].stage, ASSESSMENT)

    def test_stage_counts_and_rates(self) -> None:
        report = track(
            jsonl(
                *full_campaign("a/one", "c1"),
                rec("a/one", "c2", "assessment"),
                *full_campaign("a/two", "c1"),
                rec("a/three", "c1", "assessment"),
                rec("a/three", "c1", "approved"),
                rec("a/four", "c1", "assessment"),
            )
        )
        counts = {s.stage: s.count for s in report.stages}
        self.assertEqual(
            counts,
            {
                ASSESSMENT: 5,
                APPROVED: 3,
                ACCEPTED: 2,
                MERGED_WITHOUT_REPAIR: 2,
                REPEAT_CAMPAIGN: 1,
            },
        )
        by_stage = {s.stage: s for s in report.stages}
        self.assertEqual(by_stage[ASSESSMENT].step_rate, 1.0)
        self.assertEqual(by_stage[APPROVED].step_rate, 0.6)
        self.assertEqual(by_stage[ACCEPTED].step_rate, 0.6667)
        self.assertEqual(by_stage[ACCEPTED].overall_rate, 0.4)
        self.assertEqual(by_stage[REPEAT_CAMPAIGN].step_rate, 0.5)
        self.assertEqual(by_stage[REPEAT_CAMPAIGN].overall_rate, 0.2)

    def test_repair_after_merge_disqualifies(self) -> None:
        report = track(
            jsonl(
                *full_campaign("a/b", "c1"),
                rec("a/b", "c1", "repair"),
                rec("a/b", "c2", "assessment"),
            )
        )
        c1 = report.campaigns[0]
        self.assertEqual(c1.stage, ACCEPTED)
        self.assertTrue(c1.repaired)
        self.assertEqual(report.count(MERGED_WITHOUT_REPAIR), 0)
        self.assertEqual(report.count(REPEAT_CAMPAIGN), 0)

    def test_repair_before_merge_disqualifies(self) -> None:
        events = full_campaign("a/b", "c1")
        events.insert(3, rec("a/b", "c1", "repair"))
        report = track(jsonl(*events))
        self.assertEqual(report.campaigns[0].stage, ACCEPTED)

    def test_missing_earlier_stage_caps_progress(self) -> None:
        report = track(
            jsonl(
                rec("a/b", "c1", "assessment"),
                rec("a/b", "c1", "accepted"),
                rec("a/b", "c1", "merged"),
            )
        )
        self.assertEqual(report.campaigns[0].stage, ASSESSMENT)
        self.assertEqual(report.count(ACCEPTED), 0)
        self.assertEqual(report.count(MERGED_WITHOUT_REPAIR), 0)

    def test_without_assessment_not_counted(self) -> None:
        report = track(jsonl(rec("a/b", "c1", "approved"), rec("a/b", "c1", "merged")))
        self.assertIsNone(report.campaigns[0].stage)
        self.assertEqual(report.count(ASSESSMENT), 0)
        self.assertTrue(all(s.step_rate == 0.0 for s in report.stages))

    def test_earlier_campaign_is_not_a_repeat(self) -> None:
        report = track(jsonl(rec("a/b", "c0", "assessment"), *full_campaign("a/b", "c1")))
        progress = {c.campaign: c.stage for c in report.campaigns}
        self.assertEqual(progress["c1"], MERGED_WITHOUT_REPAIR)
        self.assertEqual(report.count(REPEAT_CAMPAIGN), 0)

    def test_other_repo_campaign_is_not_a_repeat(self) -> None:
        report = track(jsonl(*full_campaign("a/b", "c1"), rec("x/y", "c2", "assessment")))
        self.assertEqual(report.count(REPEAT_CAMPAIGN), 0)

    def test_same_campaign_id_in_different_repos_is_separate(self) -> None:
        report = track(jsonl(*full_campaign("a/b", "c1"), *full_campaign("x/y", "c1")))
        self.assertEqual(report.count(MERGED_WITHOUT_REPAIR), 2)
        self.assertEqual(
            [(c.repo, c.campaign) for c in report.campaigns], [("a/b", "c1"), ("x/y", "c1")]
        )

    def test_duplicate_events_counted_once(self) -> None:
        events = full_campaign("a/b", "c1") * 2
        report = track(jsonl(*events))
        self.assertEqual(report.count(ASSESSMENT), 1)
        self.assertEqual(report.count(MERGED_WITHOUT_REPAIR), 1)

    def test_order_follows_seq_not_input_order(self) -> None:
        kinds = ("assessment", "approved", "accepted", "merged")
        c1 = [FunnelEvent("a/b", "c1", kind, seq) for seq, kind in enumerate(kinds)]
        report = track_funnel([FunnelEvent("a/b", "c2", "assessment", 10), *c1])
        self.assertEqual(report.count(REPEAT_CAMPAIGN), 1)

    def test_empty_events(self) -> None:
        report = track_funnel([])
        self.assertEqual([s.stage for s in report.stages], list(STAGES))
        self.assertTrue(all(s.count == 0 for s in report.stages))
        self.assertEqual(report.campaigns, ())

    def test_count_unknown_stage_raises(self) -> None:
        with self.assertRaises(KeyError):
            track_funnel([]).count("bogus")

    def test_deterministic(self) -> None:
        text = jsonl(*full_campaign("z/z", "c1"), *full_campaign("a/a", "c1"))
        self.assertEqual(track(text), track(text))
        self.assertEqual([c.repo for c in track(text).campaigns], ["a/a", "z/z"])


class TestOutput(unittest.TestCase):
    def test_to_dict_is_json_serialisable(self) -> None:
        report = track(jsonl(*full_campaign("a/b", "c1")))
        data = json.loads(json.dumps(report.to_dict()))
        self.assertEqual(data["stages"][3], {
            "stage": MERGED_WITHOUT_REPAIR,
            "count": 1,
            "step_rate": 1.0,
            "overall_rate": 1.0,
        })
        self.assertEqual(
            data["campaigns"],
            [{"repo": "a/b", "campaign": "c1", "stage": MERGED_WITHOUT_REPAIR, "repaired": False}],
        )

    def test_render_markdown(self) -> None:
        report = track(jsonl(*full_campaign("a/b", "c1"), rec("x/y", "c1", "assessment")))
        markdown = render_markdown(report)
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "| Stage | Campaigns | Step rate | Overall rate |")
        self.assertIn("| assessment | 2 | 100.0% | 100.0% |", lines)
        self.assertIn("| approved | 1 | 50.0% | 50.0% |", lines)
        self.assertIn("| repeat_campaign | 0 | 0.0% | 0.0% |", lines)
        self.assertTrue(markdown.endswith("\n"))


if __name__ == "__main__":
    unittest.main()
