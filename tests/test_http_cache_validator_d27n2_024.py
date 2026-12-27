import unittest
from email.utils import formatdate

from repo_ready.http_cache_validator_d27n2_024 import (
    CacheControl,
    CacheDecision,
    evaluate_cache,
    parse_cache_control,
)

def decide(
    response: str,
    request: str = "",
    *,
    age: int = 0,
    shared: bool = True,
) -> CacheDecision:
    return evaluate_cache(
        {"Cache-Control": request},
        {"cache-control": response, "AGE": str(age)},
        request_time=100,
        response_time=100,
        now=100,
        shared=shared,
    )

class TestCacheControlParsing(unittest.TestCase):
    def test_mixed_case_and_quoted_directives(self) -> None:
        parsed = parse_cache_control(
            ' MAX-AGE = "60", S-MAXAGE=120, No-Cache="ETag, X-Trace", '
            'NO-STORE, Stale-While-Revalidate=15, Immutable, PRIVATE, Public'
        )
        self.assertEqual(
            parsed,
            CacheControl(
                max_age=60,
                s_maxage=120,
                stale_while_revalidate=15,
                no_cache=True,
                no_store=True,
                immutable=True,
                private=True,
                public=True,
            ),
        )

    def test_escaped_quote_and_comma_in_extension_are_not_directives(self) -> None:
        parsed = parse_cache_control(r'extension="some \", no-store, text",, max-age=8,')
        self.assertEqual(parsed, CacheControl(max_age=8))

    def test_absent_or_empty_field(self) -> None:
        for value in (None, "", " \t, , "):
            with self.subTest(value=value):
                self.assertEqual(parse_cache_control(value), CacheControl())

    def test_invalid_age_arguments_are_rejected(self) -> None:
        for name, attribute in (
            ("max-age", "max_age"),
            ("s-maxage", "s_maxage"),
            ("stale-while-revalidate", "stale_while_revalidate"),
        ):
            for argument in ('', '-1', '+1', '1.5', '1e3', '"-5"', '" 5 "', '１２', 'fast'):
                with self.subTest(name=name, argument=argument):
                    parsed = parse_cache_control(f"{name}={argument}, public")
                    self.assertIsNone(getattr(parsed, attribute))
                    self.assertEqual(parsed.invalid_age_directives, (name,))
                    self.assertTrue(parsed.public)

    def test_duplicate_or_missing_age_is_rejected(self) -> None:
        parsed = parse_cache_control("max-age=30, MAX-AGE=30, s-maxage, stale-while-revalidate=8")
        self.assertIsNone(parsed.max_age)
        self.assertIsNone(parsed.s_maxage)
        self.assertEqual(parsed.stale_while_revalidate, 8)
        self.assertEqual(parsed.invalid_age_directives, ("max-age", "s-maxage"))

    def test_very_long_delta_seconds_do_not_raise(self) -> None:
        self.assertEqual(parse_cache_control("max-age=" + "9" * 5000).max_age, 2**31)
        self.assertEqual(parse_cache_control("max-age=" + "0" * 5000 + "7").max_age, 7)

    def test_unsafe_field_boundaries_are_marked(self) -> None:
        for value in ('max-age=60, extension="unfinished', "max-age=60\r\nno-store"):
            with self.subTest(value=value):
                self.assertTrue(parse_cache_control(value).malformed)

class TestFreshness(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache_only(self) -> None:
        header = "max-age=10, S-MaxAge=60"
        self.assertEqual(decide(header, age=20), CacheDecision("store_fresh", 60, 20))
        self.assertEqual(
            decide(header, age=20, shared=False), CacheDecision("revalidate", 10, 20)
        )
        self.assertEqual(decide("max-age=60, s-maxage=0").action, "revalidate")

    def test_no_store_takes_precedence_over_other_directives(self) -> None:
        response = "public, max-age=60, s-maxage=80, immutable, stale-while-revalidate=10"
        for shared in (False, True):
            with self.subTest(shared=shared):
                self.assertEqual(decide(response, "no-store", shared=shared).action, "bypass")
                self.assertEqual(
                    decide(response + ", no-cache, NO-STORE", shared=shared).action,
                    "bypass",
                )

    def test_private_response_never_shared_even_when_public_is_present(self) -> None:
        header = 'public, private="Set-Cookie", s-maxage=120, max-age=60'
        self.assertEqual(decide(header).action, "bypass")
        self.assertEqual(
            decide(header, shared=False), CacheDecision("store_fresh", 60, 0)
        )

    def test_authorization_needs_explicit_permission_for_shared_cache(self) -> None:
        request = {"Authorization": "Bearer example"}
        times = {"request_time": 0, "response_time": 0, "now": 0}
        self.assertEqual(
            evaluate_cache(request, {"Cache-Control": "max-age=60"}, **times).action,
            "bypass",
        )
        self.assertEqual(
            evaluate_cache(request, {"Cache-Control": "public, max-age=60"}, **times).action,
            "store_fresh",
        )
        self.assertEqual(
            evaluate_cache(request, {"Cache-Control": "max-age=60"}, shared=False, **times).action,
            "store_fresh",
        )

    def test_no_cache_requires_validation_even_with_immutable(self) -> None:
        self.assertEqual(decide("max-age=50, immutable", age=1).action, "store_fresh")
        for response, request in (
            ("max-age=50, immutable", "no-CACHE"),
            ('max-age=50, immutable, no-cache="X-Trace"', ""),
        ):
            with self.subTest(response=response, request=request):
                self.assertEqual(decide(response, request, age=1).action, "revalidate")

    def test_freshness_is_strict_at_expiration(self) -> None:
        self.assertEqual(decide("max-age=10", age=9).action, "store_fresh")
        self.assertEqual(decide("max-age=10", age=10).action, "revalidate")
        self.assertEqual(decide("").action, "revalidate")

    def test_request_freshness_preferences(self) -> None:
        self.assertEqual(decide("max-age=100", "MAX-AGE=10", age=10).action, "store_fresh")
        self.assertEqual(decide("max-age=100", "max-age=10", age=11).action, "revalidate")
        self.assertEqual(decide("max-age=20", "min-fresh=10", age=10).action, "store_fresh")
        self.assertEqual(decide("max-age=20", "min-fresh=10", age=11).action, "revalidate")

    def test_expires_fallback_and_explicit_override(self) -> None:
        headers = {"DaTe": formatdate(100, usegmt=True), "eXpires": formatdate(140, usegmt=True)}
        times = {"request_time": 105, "response_time": 110, "now": 120}
        self.assertEqual(
            evaluate_cache({}, headers, **times), CacheDecision("store_fresh", 40, 20)
        )
        headers["Cache-Control"] = "max-age=15"
        self.assertEqual(
            evaluate_cache({}, headers, **times), CacheDecision("revalidate", 15, 20)
        )

    def test_current_age_uses_larger_of_apparent_and_corrected_age(self) -> None:
        for date, expected in ((85, 40), (60, 55), (150, 40)):
            with self.subTest(date=date):
                decision = evaluate_cache(
                    {},
                    {
                        "Date": formatdate(date, usegmt=True),
                        "Age": "25",
                        "Cache-Control": "max-age=60",
                    },
                    request_time=100,
                    response_time=105,
                    now=115,
                )
                self.assertEqual(decision, CacheDecision("store_fresh", 60, expected))

    def test_expiration_without_date_uses_response_time(self) -> None:
        decision = evaluate_cache(
            {},
            {"Expires": formatdate(140, usegmt=True)},
            request_time=100,
            response_time=105,
            now=115,
        )
        self.assertEqual(decision, CacheDecision("store_fresh", 35, 15))

class TestStaleReuse(unittest.TestCase):
    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=30, stale-while-revalidate=10, immutable"
        self.assertEqual(decide(header, age=29), CacheDecision("store_fresh", 30, 29))
        for age in (30, 35, 40):
            with self.subTest(age=age):
                self.assertEqual(
                    decide(header, age=age), CacheDecision("serve_stale", 30, age, True)
                )
        self.assertEqual(decide(header, age=41), CacheDecision("revalidate", 30, 41))

    def test_revalidation_requirements_block_stale_reuse(self) -> None:
        header = "max-age=30, stale-while-revalidate=10"
        for restriction in ("no-cache", "must-revalidate", "proxy-revalidate", "s-maxage=30"):
            with self.subTest(restriction=restriction):
                self.assertEqual(decide(f"{header}, {restriction}", age=35).action, "revalidate")
        self.assertEqual(decide(header, "no-cache, max-stale", age=35).action, "revalidate")
        self.assertEqual(decide(header, "max-age=30", age=35).action, "revalidate")
        self.assertEqual(decide(header, "min-fresh=1", age=35).action, "revalidate")
        self.assertEqual(
            decide(header + ", proxy-revalidate, s-maxage=30", age=35, shared=False).action,
            "serve_stale",
        )

    def test_request_can_allow_stale_without_background_validation(self) -> None:
        self.assertEqual(
            decide("max-age=30", "max-stale=5", age=35),
            CacheDecision("serve_stale", 30, 35),
        )
        self.assertEqual(decide("max-age=30", "max-stale=5", age=36).action, "revalidate")
        self.assertEqual(decide("max-age=30", "max-stale", age=50).action, "serve_stale")
        self.assertEqual(decide("max-age=30", "max-stale=-1", age=35).action, "revalidate")

class TestMalformedHeaders(unittest.TestCase):
    def test_invalid_effective_lifetime_cannot_grant_reuse(self) -> None:
        header = "max-age=1.5, stale-while-revalidate=30"
        self.assertEqual(decide(header, "max-stale", age=1).action, "revalidate")
        header = "max-age=100, s-maxage=-1"
        self.assertEqual(decide(header, age=1).action, "revalidate")
        self.assertEqual(decide(header, age=1, shared=False).action, "store_fresh")

    def test_invalid_request_age_or_stale_window(self) -> None:
        self.assertEqual(decide("max-age=100", "max-age=-1", age=1).action, "revalidate")
        self.assertEqual(
            decide("max-age=10, stale-while-revalidate=banana", age=11).action, "revalidate"
        )

    def test_invalid_age_header_requires_revalidation(self) -> None:
        for value in ("-1", "1.5", "1, 2", ""):
            with self.subTest(value=value):
                decision = evaluate_cache(
                    {},
                    {"Age": value, "Cache-Control": "max-age=100"},
                    request_time=0,
                    response_time=0,
                    now=1,
                )
                self.assertEqual(decision.action, "revalidate")

    def test_unterminated_quote_bypasses(self) -> None:
        self.assertEqual(decide('max-age=60, extension="unfinished, no-store').action, "bypass")

if __name__ == "__main__":
    unittest.main()
