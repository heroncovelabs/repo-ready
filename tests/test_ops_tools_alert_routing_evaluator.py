import json
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.ops_tools_alert_routing_evaluator import (
    Alert,
    HeldNotification,
    QuietHours,
    Route,
    RoutingPolicy,
    evaluate_alert,
    evaluate_alerts,
    parse_policy,
    render_routing_report,
)


def utc(day: int, hour: int, minute: int = 0) -> datetime:
    # 2026-03-02 is a Monday.
    return datetime(2026, 3, day, hour, minute, tzinfo=timezone.utc)


def alert(severity="error", subsystem="public repo", at=None, alert_id="a-1") -> Alert:
    return Alert(alert_id, severity, subsystem, at or utc(2, 12))


NIGHT = QuietHours("22:00", "06:00")


def policy(*routes: Route) -> RoutingPolicy:
    return RoutingPolicy(routes, ("fallback",))


class TestMatching(unittest.TestCase):
    def test_minimum_severity_is_inclusive(self) -> None:
        rules = policy(Route("errors", ("pager",), min_severity="error"))
        for severity, expected in (
            ("info", ("fallback",)),
            ("warning", ("fallback",)),
            ("error", ("pager",)),
            ("critical", ("pager",)),
        ):
            with self.subTest(severity=severity):
                self.assertEqual(
                    evaluate_alert(alert(severity), rules).immediate, expected
                )

    def test_subsystem_match_ignores_case_and_space(self) -> None:
        rules = policy(Route("private", ("chat",), subsystems=("Private Repo",)))
        decision = evaluate_alert(alert(subsystem=" private repo "), rules)
        self.assertEqual(decision.matched_routes, ("private",))
        self.assertFalse(decision.used_default)
        other = evaluate_alert(alert(subsystem="public repo"), rules)
        self.assertTrue(other.used_default)
        self.assertEqual(other.immediate, ("fallback",))

    def test_routes_accumulate_in_order_without_duplicates(self) -> None:
        rules = policy(
            Route("one", ("chat", "mail")),
            Route("two", ("mail", "pager")),
        )
        decision = evaluate_alert(alert(), rules)
        self.assertEqual(decision.immediate, ("chat", "mail", "pager"))
        self.assertEqual(decision.matched_routes, ("one", "two"))

    def test_stop_ends_evaluation_only_when_matched(self) -> None:
        rules = policy(
            Route("skip", ("x",), min_severity="critical", stop=True),
            Route("first", ("chat",), stop=True),
            Route("later", ("mail",)),
        )
        self.assertEqual(evaluate_alert(alert(), rules).matched_routes, ("first",))


class TestQuietHours(unittest.TestCase):
    def test_window_boundaries_across_midnight(self) -> None:
        cases = (
            (utc(2, 21, 59), None),
            (utc(2, 22), utc(3, 6)),
            (utc(3, 0), utc(3, 6)),
            (utc(3, 5, 59), utc(3, 6)),
            (utc(3, 6), None),
        )
        for moment, expected in cases:
            with self.subTest(moment=moment):
                self.assertEqual(NIGHT.release_at(moment), expected)

    def test_same_day_window(self) -> None:
        lunch = QuietHours("12:00", "13:00")
        self.assertEqual(lunch.release_at(utc(2, 12)), utc(2, 13))
        self.assertIsNone(lunch.release_at(utc(2, 13)))
        self.assertIsNone(lunch.release_at(utc(2, 11, 59)))

    def test_days_refer_to_the_day_the_window_starts(self) -> None:
        friday = QuietHours("22:00", "06:00", days=(4,))
        self.assertEqual(friday.release_at(utc(7, 1)), utc(7, 6))
        self.assertIsNone(friday.release_at(utc(6, 1)))
        self.assertIsNone(friday.release_at(utc(7, 23)))

    def test_utc_offset_defines_local_time(self) -> None:
        east = QuietHours("22:00", "06:00", utc_offset_minutes=330)
        self.assertEqual(east.release_at(utc(2, 17)), utc(3, 0, 30))
        self.assertIsNone(east.release_at(utc(2, 16)))
        same_instant = utc(2, 17).astimezone(timezone(timedelta(hours=-7)))
        self.assertEqual(east.release_at(same_instant), utc(3, 0, 30))

    def test_holds_below_bypass_severity_only(self) -> None:
        rules = policy(Route("night", ("pager",), quiet_hours=NIGHT))
        held = evaluate_alert(alert("error", at=utc(2, 23)), rules)
        self.assertEqual(held.immediate, ())
        self.assertEqual(held.held, (HeldNotification("pager", utc(3, 6)),))
        urgent = evaluate_alert(alert("critical", at=utc(2, 23)), rules)
        self.assertEqual(urgent.immediate, ("pager",))
        self.assertEqual(urgent.held, ())

    def test_custom_bypass_severity(self) -> None:
        quiet = QuietHours("22:00", "06:00", bypass_severity="error")
        rules = policy(Route("night", ("pager",), quiet_hours=quiet))
        decision = evaluate_alert(alert("error", at=utc(2, 23)), rules)
        self.assertEqual(decision.immediate, ("pager",))

    def test_immediate_delivery_wins_in_either_order(self) -> None:
        quiet = Route("quiet", ("chat",), quiet_hours=NIGHT)
        loud = Route("loud", ("chat",))
        for routes in ((quiet, loud), (loud, quiet)):
            with self.subTest(first=routes[0].name):
                decision = evaluate_alert(alert(at=utc(2, 23)), policy(*routes))
                self.assertEqual(decision.immediate, ("chat",))
                self.assertEqual(decision.held, ())

    def test_earliest_release_wins_in_either_order(self) -> None:
        long = Route("long", ("chat",), quiet_hours=NIGHT)
        short = Route("short", ("chat",), quiet_hours=QuietHours("22:00", "01:00"))
        for routes in ((long, short), (short, long)):
            with self.subTest(first=routes[0].name):
                decision = evaluate_alert(alert(at=utc(2, 23)), policy(*routes))
                self.assertEqual(
                    decision.held, (HeldNotification("chat", utc(3, 1)),)
                )

    def test_out_of_range_moment(self) -> None:
        last = datetime(9999, 12, 31, 23, tzinfo=timezone.utc)
        with self.assertRaises(ValueError):
            NIGHT.release_at(last)

    def test_invalid_moment(self) -> None:
        with self.assertRaises(ValueError):
            NIGHT.release_at(datetime(2026, 3, 2))
        with self.assertRaises(TypeError):
            NIGHT.release_at("2026-03-02")


class TestValidation(unittest.TestCase):
    def test_invalid_values(self) -> None:
        cases = (
            lambda: alert(severity="urgent"),
            lambda: alert(subsystem="  "),
            lambda: alert(alert_id=""),
            lambda: alert(at=datetime(2026, 3, 2)),
            lambda: QuietHours("24:00", "06:00"),
            lambda: QuietHours("9:00", "10:00"),
            lambda: QuietHours("06:00", "06:00"),
            lambda: QuietHours("22:00", "06:00", utc_offset_minutes=1440),
            lambda: QuietHours("22:00", "06:00", days=()),
            lambda: QuietHours("22:00", "06:00", days=(7,)),
            lambda: Route("r", ()),
            lambda: Route("r", ("c",), min_severity="low"),
            lambda: RoutingPolicy((), ()),
            lambda: policy(Route("r", ("a",)), Route("r", ("b",))),
        )
        for index, build in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(ValueError):
                build()

    def test_invalid_types(self) -> None:
        cases = (
            lambda: Alert("a", "info", "public repo", "noon"),
            lambda: alert(severity=3),
            lambda: QuietHours("22:00", "06:00", utc_offset_minutes=True),
            lambda: QuietHours("22:00", "06:00", days=("mon",)),
            lambda: Route("r", "chat"),
            lambda: Route("r", ("c",), stop=1),
            lambda: Route("r", ("c",), quiet_hours="night"),
            lambda: RoutingPolicy(("r",), ("c",)),
            lambda: evaluate_alert({}, policy()),
            lambda: evaluate_alert(alert(), {}),
            lambda: render_routing_report([{}]),
        )
        for index, build in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(TypeError):
                build()


class TestBatchParsingAndReport(unittest.TestCase):
    DATA = {
        "default_channels": ["fallback"],
        "routes": [
            {
                "name": "private",
                "channels": ["chat"],
                "min_severity": "warning",
                "subsystems": ["private repo"],
                "quiet_hours": {"start": "22:00", "end": "06:00"},
                "stop": True,
            }
        ],
    }

    def test_parse_policy_from_json(self) -> None:
        parsed = parse_policy(json.loads(json.dumps(self.DATA)))
        expected = policy(
            Route("private", ("chat",), "warning", ("private repo",), NIGHT, True)
        )
        self.assertEqual(parsed, expected)

    def test_parse_policy_rejects_bad_shapes(self) -> None:
        route = {"name": "r", "channels": ["c"]}
        for data in (
            {"routes": []},
            {"routes": [{**route, "stpo": True}], "default_channels": ["c"]},
            {"routes": [{"name": "r"}], "default_channels": ["c"]},
            {
                "routes": [{**route, "quiet_hours": {"start": "22:00"}}],
                "default_channels": ["c"],
            },
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                parse_policy(data)
        with self.assertRaises(TypeError):
            parse_policy([])

    def test_batch_preserves_order_and_rejects_duplicates(self) -> None:
        rules = policy()
        first, second = alert(alert_id="b"), alert(alert_id="a")
        decisions = evaluate_alerts([first, second], rules)
        self.assertEqual([d.alert_id for d in decisions], ["b", "a"])
        self.assertEqual(decisions, evaluate_alerts([first, second], rules))
        with self.assertRaises(ValueError):
            evaluate_alerts([first, first], rules)

    def test_decision_to_dict(self) -> None:
        decision = evaluate_alert(
            alert("warning", "private repo", utc(2, 23)), parse_policy(self.DATA)
        )
        self.assertEqual(
            decision.to_dict(),
            {
                "alert_id": "a-1",
                "severity": "warning",
                "subsystem": "private repo",
                "immediate": [],
                "held": [
                    {"channel": "chat", "release_at": "2026-03-03T06:00:00+00:00"}
                ],
                "matched_routes": ["private"],
                "used_default": False,
            },
        )

    def test_report_text(self) -> None:
        decisions = evaluate_alerts(
            [
                alert("warning", "private repo", utc(2, 23), "held"),
                alert("info", "public repo", utc(2, 23), "default"),
            ],
            parse_policy(self.DATA),
        )
        self.assertEqual(
            render_routing_report(decisions),
            "Alert routing report\n"
            "held [warning] private repo\n"
            "  hold until 2026-03-03T06:00:00+00:00: chat\n"
            "default [info] public repo\n"
            "  notify now: fallback\n"
            "  no route matched; default channels used\n"
            "The Ormas team",
        )

    def test_empty_report(self) -> None:
        self.assertEqual(
            render_routing_report([]),
            "Alert routing report\nNo alerts.\nThe Ormas team",
        )


if __name__ == "__main__":
    unittest.main()
