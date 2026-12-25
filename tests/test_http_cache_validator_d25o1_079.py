import unittest

from repo_ready.http_cache_validator_d25o1_079 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

NO_REQUEST = CacheControl()


def action(response: str, *, age: int, shared: bool, request: str = "", **kwargs: bool) -> str:
    return decide(
        parse_cache_control(request),
        parse_cache_control(response),
        age=age,
        shared=shared,
        **kwargs,
    ).action


class ParseTests(unittest.TestCase):
    def test_parses_every_directive_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, PRIVATE, Public"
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

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_multiple_field_lines_are_combined(self) -> None:
        cc = parse_cache_control(["max-age=10", "public"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="45"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 45)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=500").max_age, 5)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("must-understand, foo=bar"), CacheControl())

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)


class MalformedTests(unittest.TestCase):
    def test_malformed_age_directives_are_rejected(self) -> None:
        for header in (
            "max-age=-1",
            "max-age=1.5",
            "max-age=abc",
            "max-age=",
            "max-age",
            'max-age="-3"',
            "max-age=١٢",
        ):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_malformed_directives_do_not_affect_others(self) -> None:
        cc = parse_cache_control("s-maxage=-10, stale-while-revalidate=x, public, max-age=30")
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.public)

    def test_invalid_max_age_makes_response_stale(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=-5"), shared=False), 0)
        self.assertEqual(action("max-age=-5", age=0, shared=False), REVALIDATE)

    def test_invalid_s_maxage_makes_response_stale_in_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=oops")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_invalid_stale_while_revalidate_is_ignored(self) -> None:
        self.assertEqual(
            action("max-age=10, stale-while-revalidate=-1", age=15, shared=False), REVALIDATE
        )

    def test_parse_delta_seconds_rejects_non_integers(self) -> None:
        for value in ("-1", "1.0", "", " ", "1e3", True, -4, 2.5, None, ["1"]):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
        self.assertEqual(parse_delta_seconds(" 7 "), 7)
        self.assertEqual(parse_delta_seconds(0), 0)


class FreshnessTests(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)
        self.assertEqual(action("max-age=60, s-maxage=600", age=300, shared=True), STORE_FRESH)
        self.assertEqual(action("max-age=60, s-maxage=600", age=300, shared=False), REVALIDATE)

    def test_s_maxage_zero_overrides_max_age(self) -> None:
        self.assertEqual(action("max-age=600, s-maxage=0", age=1, shared=True), REVALIDATE)

    def test_no_freshness_information_is_stale(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_current_age_follows_rfc_9111(self) -> None:
        age = current_age(
            request_time=1000, response_time=1002, now=1100, date_value=990, age_value="30"
        )
        # corrected_initial_age = max(12, 30 + 2) = 32; resident_time = 98
        self.assertEqual(age, 130)

    def test_current_age_uses_apparent_age_when_larger(self) -> None:
        age = current_age(request_time=1000, response_time=1000, now=1010, date_value=900)
        self.assertEqual(age, 110)

    def test_current_age_ignores_malformed_age_header(self) -> None:
        for bad in ("-5", "abc", "1.5"):
            with self.subTest(age_value=bad):
                age = current_age(
                    request_time=1000, response_time=1000, now=1010, age_value=bad
                )
                self.assertEqual(age, 10)

    def test_current_age_never_negative_with_clock_skew(self) -> None:
        age = current_age(request_time=1000, response_time=1000, now=990, date_value=2000)
        self.assertEqual(age, 0)


class DecisionTests(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide(NO_REQUEST, parse_cache_control("max-age=60"), age=10, shared=True)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(action("max-age=60", age=60, shared=False), REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, public, immutable, stale-while-revalidate=60"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(action(header, age=0, shared=shared), BYPASS)
                self.assertEqual(action("no-cache, " + header, age=0, shared=shared), BYPASS)
        self.assertEqual(action("max-age=600", age=0, shared=True, request="NO-STORE"), BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(action("private, max-age=60", age=0, shared=True), BYPASS)
        self.assertEqual(action("private, max-age=60", age=0, shared=False), STORE_FRESH)

    def test_authorization_requires_public_or_s_maxage_in_shared_cache(self) -> None:
        kwargs = {"has_authorization": True}
        self.assertEqual(action("max-age=60", age=0, shared=True, **kwargs), BYPASS)
        self.assertEqual(action("public, max-age=60", age=0, shared=True, **kwargs), STORE_FRESH)
        self.assertEqual(action("s-maxage=60", age=0, shared=True, **kwargs), STORE_FRESH)
        self.assertEqual(action("max-age=60", age=0, shared=False, **kwargs), STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(action("no-cache, max-age=600", age=0, shared=False), REVALIDATE)
        self.assertEqual(
            action("max-age=600", age=0, shared=False, request="no-cache"), REVALIDATE
        )
        self.assertEqual(
            action("max-age=600, immutable", age=0, shared=False, request="no-cache"), REVALIDATE
        )

    def test_request_max_age_limits_acceptable_age(self) -> None:
        request = "max-age=50"
        self.assertEqual(action("max-age=600", age=100, shared=False, request=request), REVALIDATE)
        self.assertEqual(action("max-age=600", age=40, shared=False, request=request), STORE_FRESH)

    def test_immutable_survives_reload(self) -> None:
        self.assertEqual(
            action("max-age=600, immutable", age=100, shared=False, request="max-age=0"),
            STORE_FRESH,
        )
        self.assertEqual(action("max-age=600, immutable", age=700, shared=False), REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(action(header, age=59, shared=False), STORE_FRESH)
        self.assertEqual(action(header, age=60, shared=False), SERVE_STALE)
        self.assertEqual(action(header, age=90, shared=False), SERVE_STALE)
        self.assertEqual(action(header, age=91, shared=False), REVALIDATE)

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        header = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(action(header, age=110, shared=True), SERVE_STALE)
        self.assertEqual(action(header, age=110, shared=False), REVALIDATE)

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        header = "no-cache, max-age=0, stale-while-revalidate=60"
        self.assertEqual(action(header, age=5, shared=False), REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        request = parse_cache_control("max-age=100")
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        first = decide(request, response, age=70, shared=True)
        self.assertEqual(first, decide(request, response, age=70, shared=True))
        self.assertEqual(first.action, SERVE_STALE)


if __name__ == "__main__":
    unittest.main()
