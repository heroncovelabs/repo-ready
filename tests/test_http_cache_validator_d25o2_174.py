import unittest
from dataclasses import FrozenInstanceError

from repo_ready.http_cache_validator_d25o2_174 import (
    ACTIONS,
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC"
        )
        self.assertEqual(
            cc,
            CacheControl(
                max_age=60,
                s_maxage=120,
                stale_while_revalidate=30,
                no_cache=True,
                no_store=True,
                immutable=True,
                private=True,
                public=True,
            ),
        )

    def test_empty_and_none_give_defaults(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_arguments_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="90"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 90)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("must-revalidate, foo=bar, max-age=5")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)

    def test_result_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_cache_control("max-age=1").max_age = 2  # type: ignore[misc]


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_deltas_are_rejected_without_raising(self) -> None:
        for header in (
            "max-age=-1",
            "max-age=1.5",
            "max-age=abc",
            "max-age=",
            "max-age",
            "max-age=+5",
            'max-age="-3"',
        ):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_invalid_names_are_sorted_and_valid_directives_kept(self) -> None:
        cc = parse_cache_control(
            "stale-while-revalidate=x, s-maxage=-5, no-store, max-age=1e3"
        )
        self.assertTrue(cc.no_store)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_garbage_header_does_not_crash(self) -> None:
        cc = parse_cache_control('"unterminated, =, max-age==5, ,,')
        self.assertIsInstance(cc, CacheControl)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("42"), 42)
        self.assertEqual(parse_delta_seconds(7), 7)
        for bad in ("-1", "4.2", "", None, -3, True, 1.0):
            with self.subTest(bad=bad):
                self.assertIsNone(parse_delta_seconds(bad))

    def test_invalid_max_age_makes_response_stale(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=abc", shared=False), 0)
        decision = decide_cache_action("max-age=-10", shared=False, age=0)
        self.assertEqual(decision.action, "revalidate")

    def test_invalid_s_maxage_in_shared_cache_is_not_rescued_by_max_age(self) -> None:
        self.assertEqual(freshness_lifetime("s-maxage=x, max-age=60", shared=True), 0)
        self.assertEqual(freshness_lifetime("s-maxage=x, max-age=60", shared=False), 60)

    def test_malformed_age_header_is_ignored(self) -> None:
        times = {"date": 100, "request_time": 100, "response_time": 100, "now": 110}
        for age_header in ("-5", "abc", "1.5", ""):
            with self.subTest(age_header=age_header):
                self.assertEqual(current_age(age_header=age_header, **times), 10)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches_only(self) -> None:
        header = "max-age=60, s-maxage=300"
        self.assertEqual(freshness_lifetime(header, shared=True), 300)
        self.assertEqual(freshness_lifetime(header, shared=False), 60)

    def test_expires_used_without_max_age(self) -> None:
        self.assertEqual(freshness_lifetime(None, shared=False, date=1000, expires=1600), 600)
        self.assertEqual(freshness_lifetime(None, shared=False, date=1000, expires=900), 0)
        self.assertEqual(
            freshness_lifetime("max-age=5", shared=False, date=1000, expires=1600), 5
        )

    def test_no_freshness_information_gives_zero(self) -> None:
        self.assertEqual(freshness_lifetime("public", shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            date=1000, request_time=1002, response_time=1005, now=1065, age_header="10"
        )
        # corrected_initial_age = max(5, 10 + 3) = 13; resident time = 60.
        self.assertEqual(age, 73)

    def test_apparent_age_wins_over_small_age_header(self) -> None:
        age = current_age(date=900, request_time=1000, response_time=1000, now=1000, age_header=5)
        self.assertEqual(age, 100)

    def test_list_age_header_uses_first_member(self) -> None:
        age = current_age(date=0, request_time=0, response_time=0, now=0, age_header="7, 99")
        self.assertEqual(age, 7)

    def test_clock_skew_never_gives_negative_age(self) -> None:
        age = current_age(date=2000, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 0)


def _action(response: str, request: str | None = None, *, shared: bool = False, age: int) -> str:
    return decide_cache_action(response, request, shared=shared, age=age).action


class TestDecideCacheAction(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide_cache_action("max-age=60", shared=False, age=10)
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)
        self.assertIn(decision.action, ACTIONS)

    def test_s_maxage_override_changes_the_decision(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(_action(header, shared=True, age=120), "store_fresh")
        self.assertEqual(_action(header, shared=False, age=120), "revalidate")

    def test_no_store_takes_precedence_over_everything(self) -> None:
        header = "max-age=600, s-maxage=600, stale-while-revalidate=60, immutable, no-store"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(_action(header, shared=shared, age=0), "bypass")

    def test_request_no_store_bypasses(self) -> None:
        self.assertEqual(_action("max-age=600", "No-Store", age=0), "bypass")

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(_action("private, max-age=60", shared=True, age=0), "bypass")
        self.assertEqual(_action("private, max-age=60", shared=False, age=0), "store_fresh")

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        self.assertEqual(_action("no-cache, max-age=600", age=0), "revalidate")

    def test_request_no_cache_and_max_age_revalidate(self) -> None:
        self.assertEqual(_action("max-age=600", "no-cache", age=0), "revalidate")
        self.assertEqual(_action("max-age=600", "max-age=30", age=31), "revalidate")
        self.assertEqual(_action("max-age=600", "max-age=30", age=30), "store_fresh")

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(_action(header, "no-cache", age=10), "store_fresh")
        self.assertEqual(_action(header, "no-cache", age=600), "revalidate")

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(_action(header, age=59), "store_fresh")
        self.assertEqual(_action(header, age=60), "serve_stale")
        self.assertEqual(_action(header, age=90), "serve_stale")
        self.assertEqual(_action(header, age=91), "revalidate")

    def test_malformed_stale_while_revalidate_does_not_serve_stale(self) -> None:
        self.assertEqual(_action("max-age=60, stale-while-revalidate=-1", age=70), "revalidate")

    def test_accepts_parsed_cache_control(self) -> None:
        decision = decide_cache_action(CacheControl(max_age=5), CacheControl(), shared=True, age=1)
        self.assertEqual(decision.action, "store_fresh")

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=60, stale-while-revalidate=30", "max-age=100")
        first = decide_cache_action(*args, shared=True, age=75)
        self.assertEqual(first, decide_cache_action(*args, shared=True, age=75))


if __name__ == "__main__":
    unittest.main()
