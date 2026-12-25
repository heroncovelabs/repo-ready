import unittest
from email.utils import formatdate

from repo_ready.http_cache_validator_d24e1_105 import (
    ACTIONS,
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    CacheDecision,
    compute_current_age,
    compute_freshness_lifetime,
    decide_cache_action,
    parse_cache_control,
    parse_delta_seconds,
    parse_http_date,
)

T0 = 1_700_000_000
MALFORMED_SECONDS = ("-1", "+1", "1.5", "abc", "", " 5", "1e3", "0x10", "1_000", "\u0665", '"', '"-1"')


def decide(
    response: str | None,
    *,
    age: float = 0,
    shared: bool = False,
    request: str | None = None,
    **headers: str,
) -> CacheDecision:
    """Decide for a response received at T0 and looked up ``age`` seconds later."""
    return decide_cache_action(
        {"Cache-Control": response, **headers},
        now=T0 + age,
        request_time=T0,
        response_time=T0,
        shared=shared,
        request_headers={"Cache-Control": request},
    )


class TestParse(unittest.TestCase):
    def test_response_directives_are_case_insensitive(self) -> None:
        value = (
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, Stale-While-Revalidate=30, "
            "IMMUTABLE, Private, PUBLIC, Must-Revalidate, Proxy-Revalidate"
        )
        expected = CacheControl(
            max_age=60,
            s_maxage=120,
            stale_while_revalidate=30,
            no_cache=True,
            no_store=True,
            must_revalidate=True,
            proxy_revalidate=True,
            immutable=True,
            private=True,
            public=True,
        )
        for variant in (value, value.lower(), value.upper()):
            with self.subTest(variant=variant):
                self.assertEqual(parse_cache_control(variant), expected)

    def test_request_directives(self) -> None:
        self.assertEqual(
            parse_cache_control("MAX-AGE=0, Max-Stale=5, min-Fresh=7, no-cache"),
            CacheControl(max_age=0, max_stale=5, min_fresh=7, no_cache=True),
        )
        self.assertEqual(parse_cache_control("max-stale"), CacheControl(max_stale_any=True))

    def test_empty_unknown_and_repeated_lines(self) -> None:
        for value in (None, "", " , ,", "foo, bar=1, =, max-ages=5"):
            with self.subTest(value=value):
                self.assertEqual(parse_cache_control(value), CacheControl())
        self.assertEqual(
            parse_cache_control(["max-age=5", "public"]), CacheControl(max_age=5, public=True)
        )

    def test_quoted_arguments(self) -> None:
        self.assertEqual(parse_cache_control('max-age="60"'), CacheControl(max_age=60))
        self.assertEqual(
            parse_cache_control('ext="no-store, \\", private", no-cache="Set-Cookie, X"'),
            CacheControl(no_cache=True),
        )

    def test_unterminated_quote_does_not_hide_directives(self) -> None:
        self.assertEqual(
            parse_cache_control('private="a, no-store'), CacheControl(private=True, no_store=True)
        )

    def test_first_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=1, max-age=9").max_age, 1)
        self.assertEqual(parse_cache_control("max-age=-1, max-age=9"), CacheControl(invalid=("max-age",)))


class TestMalformed(unittest.TestCase):
    def test_malformed_seconds_are_rejected_for_every_directive(self) -> None:
        for name in ("max-age", "s-maxage", "stale-while-revalidate", "max-stale", "min-fresh"):
            for argument in MALFORMED_SECONDS:
                with self.subTest(name=name, argument=argument):
                    self.assertEqual(
                        parse_cache_control(f"{name}={argument}, public"),
                        CacheControl(public=True, invalid=(name,)),
                    )

    def test_missing_argument_and_whitespace_before_equals(self) -> None:
        for value in ("max-age", "max-age =5"):
            with self.subTest(value=value):
                self.assertEqual(parse_cache_control(value), CacheControl(invalid=("max-age",)))

    def test_huge_values_are_clamped(self) -> None:
        for value in (str(MAX_DELTA_SECONDS + 1), "9" * 10_000):
            self.assertEqual(parse_delta_seconds(value), MAX_DELTA_SECONDS)
        self.assertEqual(parse_delta_seconds("0" * 10_000 + "7"), 7)

    def test_malformed_lifetime_is_revalidated(self) -> None:
        expires = formatdate(T0 + 500, usegmt=True)
        for argument in MALFORMED_SECONDS:
            with self.subTest(argument=argument):
                decision = decide(
                    f"max-age={argument}, stale-while-revalidate=60", Expires=expires
                )
                self.assertEqual(decision.action, REVALIDATE)
                self.assertIsNone(decision.freshness_lifetime)

    def test_malformed_s_maxage_only_affects_shared_caches(self) -> None:
        self.assertEqual(decide("s-maxage=-5, max-age=60", shared=True).action, REVALIDATE)
        self.assertEqual(decide("s-maxage=-5, max-age=60", shared=False).action, STORE_FRESH)

    def test_malformed_stale_window_is_ignored(self) -> None:
        value = "max-age=10, stale-while-revalidate=-60"
        self.assertEqual(decide(value, age=5).action, STORE_FRESH)
        self.assertEqual(decide(value, age=15).action, REVALIDATE)

    def test_malformed_age_header_is_ignored(self) -> None:
        for age in ("-5", "1.5", "old", ""):
            with self.subTest(age=age):
                self.assertEqual(decide("max-age=10", age=3, Age=age).current_age, 3)
        self.assertEqual(decide("max-age=10", age=3, Age="4, 100").current_age, 7)

    def test_malformed_dates(self) -> None:
        for value in ("0", "", "-1", "not a date", "Thu, 99 Foo 2020 99:99:99 GMT"):
            with self.subTest(value=value):
                self.assertIsNone(parse_http_date(value))
                decision = decide(None, Expires=value, Date=value)
                self.assertEqual((decision.action, decision.freshness_lifetime), (REVALIDATE, 0))


class TestFreshnessAndAge(unittest.TestCase):
    def test_lifetime_precedence(self) -> None:
        both = CacheControl(max_age=60, s_maxage=300)
        dates = {"date": T0, "expires": T0 + 10}
        self.assertEqual(compute_freshness_lifetime(both, shared=True, **dates), 300)
        self.assertEqual(compute_freshness_lifetime(both, shared=False, **dates), 60)
        self.assertEqual(compute_freshness_lifetime(CacheControl(), shared=True, **dates), 10)
        self.assertIsNone(compute_freshness_lifetime(CacheControl(), shared=True))

    def test_expired_expires_is_zero(self) -> None:
        lifetime = compute_freshness_lifetime(
            CacheControl(), shared=False, date=T0, expires=T0 - 10
        )
        self.assertEqual(lifetime, 0)

    def test_current_age(self) -> None:
        times = {"now": T0 + 20, "request_time": T0 - 2, "response_time": T0}
        # Age 5 + delay 2 + resident 20.
        self.assertEqual(compute_current_age(**times, date=T0 - 3, age=5), 27)
        # The apparent age of 30 is larger than 7.
        self.assertEqual(compute_current_age(**times, date=T0 - 30, age=5), 50)

    def test_clock_skew_never_gives_negative_age(self) -> None:
        age = compute_current_age(
            now=T0 - 5, request_time=T0 + 5, response_time=T0, date=T0 + 100
        )
        self.assertEqual(age, 0)

    def test_expires_and_date_headers(self) -> None:
        headers = {
            "Date": formatdate(T0 - 10, usegmt=True),
            "Expires": formatdate(T0 + 20, usegmt=True),
        }
        decision = decide(None, age=5, **headers)
        self.assertEqual(decision, CacheDecision(STORE_FRESH, "fresh", 30, 15))


class TestDecisions(unittest.TestCase):
    def assert_action(self, expected: str, response: str | None, **kwargs: object) -> None:
        self.assertEqual(decide(response, **kwargs).action, expected)

    def test_action_names(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "revalidate", "serve_stale", "bypass"))

    def test_freshness_boundary(self) -> None:
        self.assert_action(STORE_FRESH, "max-age=60", age=59)
        self.assert_action(REVALIDATE, "max-age=60", age=60)
        self.assert_action(REVALIDATE, None)

    def test_s_maxage_override(self) -> None:
        longer = "max-age=10, s-maxage=100"
        self.assert_action(STORE_FRESH, longer, age=50, shared=True)
        self.assert_action(REVALIDATE, longer, age=50, shared=False)
        shorter = "s-maxage=0, max-age=100"
        self.assert_action(REVALIDATE, shorter, age=50, shared=True)
        self.assert_action(STORE_FRESH, shorter, age=50, shared=False)

    def test_no_store_precedence(self) -> None:
        value = "public, immutable, max-age=60, s-maxage=60, no-cache, No-Store"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assert_action(BYPASS, value, shared=shared)
                self.assert_action(BYPASS, "max-age=60", shared=shared, request="no-store")

    def test_private_and_public(self) -> None:
        self.assert_action(BYPASS, "private, public, max-age=60", shared=True)
        self.assert_action(STORE_FRESH, "private, max-age=60", shared=False)
        self.assert_action(STORE_FRESH, "public, max-age=60", shared=True)

    def test_no_cache_requires_revalidation(self) -> None:
        self.assert_action(REVALIDATE, "no-cache, max-age=60, stale-while-revalidate=60")
        self.assert_action(REVALIDATE, "max-age=60, immutable", request="no-cache")

    def test_stale_while_revalidate_window(self) -> None:
        value = "max-age=10, stale-while-revalidate=20"
        for shared in (True, False):
            for age, expected in (
                (9, STORE_FRESH),
                (10, SERVE_STALE),
                (30, SERVE_STALE),
                (31, REVALIDATE),
            ):
                with self.subTest(shared=shared, age=age):
                    self.assert_action(expected, value, age=age, shared=shared)

    def test_directives_that_forbid_serving_stale(self) -> None:
        window = "max-age=10, stale-while-revalidate=20"
        for extra, shared_action, private_action in (
            ("must-revalidate", REVALIDATE, REVALIDATE),
            ("proxy-revalidate", REVALIDATE, SERVE_STALE),
            ("s-maxage=10", REVALIDATE, SERVE_STALE),
        ):
            with self.subTest(extra=extra):
                value = f"{window}, {extra}"
                self.assert_action(shared_action, value, age=15, shared=True, request="max-stale")
                self.assert_action(private_action, value, age=15, shared=False)

    def test_request_limits(self) -> None:
        self.assert_action(STORE_FRESH, "max-age=60", age=5, request="max-age=5")
        self.assert_action(REVALIDATE, "max-age=60", age=6, request="max-age=5")
        self.assert_action(STORE_FRESH, "max-age=60", age=50, request="min-fresh=10")
        self.assert_action(REVALIDATE, "max-age=60", age=51, request="min-fresh=10")
        self.assert_action(SERVE_STALE, "max-age=60", age=65, request="max-stale=5")
        self.assert_action(REVALIDATE, "max-age=60", age=66, request="max-stale=5")
        self.assert_action(SERVE_STALE, "max-age=60", age=6000, request="max-stale")

    def test_immutable_ignores_reload_only_while_fresh(self) -> None:
        value = "max-age=60, immutable"
        self.assert_action(STORE_FRESH, value, age=30, request="max-age=0")
        self.assert_action(REVALIDATE, value, age=60, request="max-age=0")

    def test_authorized_requests_in_shared_caches(self) -> None:
        for value, shared, expected in (
            ("max-age=60", True, BYPASS),
            ("max-age=60", False, STORE_FRESH),
            ("max-age=60, public", True, STORE_FRESH),
            ("max-age=60, must-revalidate", True, STORE_FRESH),
            ("s-maxage=60", True, STORE_FRESH),
        ):
            with self.subTest(value=value, shared=shared):
                decision = decide_cache_action(
                    {"cache-control": value},
                    now=T0,
                    request_time=T0,
                    response_time=T0,
                    shared=shared,
                    request_headers={"AUTHORIZATION": "Bearer x"},
                )
                self.assertEqual(decision.action, expected)


if __name__ == "__main__":
    unittest.main()
