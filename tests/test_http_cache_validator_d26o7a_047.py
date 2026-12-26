import unittest

from repo_ready.http_cache_validator_d26o7a_047 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


def _action(request: str | None, response: str | None, age: int, shared: bool) -> str:
    return decide_cache_action(request, response, age=age, shared=shared).action


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "PUBLIC, Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, ())

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('max-age="30", no-cache="Set-Cookie, X-Foo", foo=bar')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.extensions, {"foo": "bar"})

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_malformed_delta_seconds_are_rejected(self) -> None:
        for value in ("-5", "1.5", "abc", "", "1e3", "+7", "٣"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-1")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))

    def test_delta_seconds_capped(self) -> None:
        self.assertEqual(parse_delta_seconds("9" * 30), MAX_DELTA_SECONDS)
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertIsNone(parse_delta_seconds(None))


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_only_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = parse_cache_control("public")
        lifetime = freshness_lifetime(cc, shared=True, expires=1100, date=1000)
        self.assertEqual(lifetime, 100)
        lifetime = freshness_lifetime(cc, shared=True, expires=900, date=1000)
        self.assertEqual(lifetime, 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_freshness_directive_means_stale(self) -> None:
        cc = parse_cache_control("max-age=-1")
        lifetime = freshness_lifetime(cc, shared=False, expires=2000, date=1000)
        self.assertEqual(lifetime, 0)
        cc = parse_cache_control("max-age=60, s-maxage=abc")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_current_age(self) -> None:
        age = current_age(
            date_value=1000,
            request_time=1001,
            response_time=1003,
            now=1013,
            age_header="5",
        )
        # corrected_initial_age = max(3, 5 + 2) = 7; resident time = 10
        self.assertEqual(age, 17)

    def test_current_age_ignores_malformed_age_header(self) -> None:
        for header in ("-3", "abc", "2.5"):
            with self.subTest(header=header):
                age = current_age(
                    date_value=1000,
                    request_time=1000,
                    response_time=1000,
                    now=1010,
                    age_header=header,
                )
                self.assertEqual(age, 10)


class TestDecideCacheAction(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide_cache_action(None, "max-age=60", age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)
        self.assertTrue(decision.is_fresh)

    def test_s_maxage_override_changes_action(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(_action(None, header, age=120, shared=True), STORE_FRESH)
        self.assertEqual(_action(None, header, age=120, shared=False), REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        response = "max-age=600, s-maxage=600, stale-while-revalidate=60, NO-STORE"
        self.assertEqual(_action(None, response, age=0, shared=True), BYPASS)
        self.assertEqual(_action("no-store", "max-age=60", age=0, shared=False), BYPASS)
        both = "no-store, no-cache, immutable"
        self.assertEqual(_action("no-cache", both, age=0, shared=False), BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(_action(None, header, age=0, shared=True), BYPASS)
        self.assertEqual(_action(None, header, age=0, shared=False), STORE_FRESH)

    def test_no_cache_requires_revalidation(self) -> None:
        header = "no-cache, max-age=60"
        self.assertEqual(_action(None, header, age=0, shared=False), REVALIDATE)
        action = _action("No-Cache", "max-age=60", age=0, shared=True)
        self.assertEqual(action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(_action(None, header, age=59, shared=False), STORE_FRESH)
        self.assertEqual(_action(None, header, age=75, shared=False), SERVE_STALE)
        self.assertEqual(_action(None, header, age=90, shared=False), SERVE_STALE)
        self.assertEqual(_action(None, header, age=91, shared=False), REVALIDATE)

    def test_stale_without_window_revalidates(self) -> None:
        decision = decide_cache_action(None, "max-age=60", age=61, shared=True)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertFalse(decision.is_fresh)

    def test_request_max_age_and_immutable(self) -> None:
        header = "max-age=600"
        self.assertEqual(_action("max-age=0", header, age=5, shared=False), REVALIDATE)
        header = "max-age=600, immutable"
        self.assertEqual(_action("max-age=0", header, age=5, shared=False), STORE_FRESH)

    def test_malformed_headers_do_not_crash(self) -> None:
        decision = decide_cache_action(
            "max-age=-1",
            "max-age=1.5, stale-while-revalidate=x",
            age=0,
            shared=True,
        )
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertIn("invalid request directive: max-age", decision.reasons)
        self.assertIn("invalid response directive: max-age", decision.reasons)
        self.assertIn(
            "invalid response directive: stale-while-revalidate", decision.reasons
        )
        for garbage in ('"', "=,=,", "max-age==5", ",,,max-age", "\x00\xff"):
            with self.subTest(garbage=garbage):
                action = _action(garbage, garbage, age=3, shared=True)
                self.assertEqual(action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=0", "max-age=60, stale-while-revalidate=10")
        first = decide_cache_action(*args, age=65, shared=True)
        self.assertEqual(first, decide_cache_action(*args, age=65, shared=True))


if __name__ == "__main__":
    unittest.main()
