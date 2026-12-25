import copy
import unittest

from repo_ready.openapi_diff_d25o5_177 import (
    BREAKING,
    NON_BREAKING,
    ApiChange,
    OpenApiDiffResult,
    diff_openapi,
)


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = {
    "openapi": "3.0.3",
    "info": {"title": "t", "version": "1"},
    "paths": {
        "/users": {
            "get": {
                "parameters": [
                    {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                    {
                        "name": "sort",
                        "in": "query",
                        "schema": {"type": "string", "enum": ["asc", "desc"]},
                    },
                ],
                "responses": {
                    "200": _json(
                        {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
                    ),
                },
            },
            "post": {
                "requestBody": _json(
                    {
                        "type": "object",
                        "required": ["name"],
                        "properties": {
                            "name": {"type": "string"},
                            "address": {
                                "type": "object",
                                "properties": {
                                    "city": {"type": "string"},
                                    "zip": {"type": "string"},
                                },
                            },
                        },
                    }
                ),
                "responses": {"201": _json({"$ref": "#/components/schemas/User"})},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _json({"$ref": "#/components/schemas/User"})}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    },
    "components": {
        "schemas": {
            "User": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "role": {"type": "string", "enum": ["admin", "member"]},
                    "profile": {
                        "type": "object",
                        "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                },
            }
        }
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _post_body(spec):
    return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]


def _summary(result):
    return [(c.kind, c.severity, c.path, c.method, c.location) for c in result.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        result = diff_openapi(BASE, _candidate())
        self.assertEqual(result, OpenApiDiffResult((), False))

    def test_documents_without_paths(self) -> None:
        self.assertFalse(diff_openapi({}, {"openapi": "3.1.0"}).has_breaking_changes)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi(BASE, "not a dict")


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/health"]
        result = diff_openapi(BASE, candidate)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            _summary(result), [("path_removed", BREAKING, "/health", None, "")]
        )

    def test_removed_method(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [("operation_removed", BREAKING, "/users/{id}", "delete", "")],
        )

    def test_removed_response_status(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/health"]["get"]["responses"] = {"204": {"description": "ok"}}
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                ("response_status_removed", BREAKING, "/health", "get", "response[200]"),
                ("response_status_added", NON_BREAKING, "/health", "get", "response[204]"),
            ],
        )

    def test_removed_response_property_via_ref(self) -> None:
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]["properties"]["name"]
        result = diff_openapi(BASE, candidate)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            _summary(result),
            [
                ("response_property_removed", BREAKING, "/users", "get",
                 "response[200][application/json][].name"),
                ("response_property_removed", BREAKING, "/users", "post",
                 "response[201][application/json].name"),
                ("response_property_removed", BREAKING, "/users/{id}", "get",
                 "response[200][application/json].name"),
            ],
        )

    def test_removed_media_type(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["post"]["requestBody"]["content"] = {
            "text/plain": {"schema": {"type": "string"}}
        }
        self.assertEqual(
            [(c.kind, c.severity) for c in diff_openapi(BASE, candidate).changes],
            [("media_type_removed", BREAKING), ("media_type_added", NON_BREAKING)],
        )


class TestParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(BASE, candidate)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            _summary(result),
            [("required_parameter_added", BREAKING, "/users", "get",
              "parameter[header:tenant]")],
        )

    def test_optional_parameter_became_required(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("parameter_became_required", BREAKING, "/users", "get",
              "parameter[query:limit]")],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        result = diff_openapi(BASE, candidate)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(
            _summary(result),
            [("optional_parameter_added", NON_BREAKING, "/users", "get", "parameter[query:q]")],
        )

    def test_path_level_parameter_inherited_by_new_method(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users/{id}"]["parameters"].append(
            {"name": "If-Match", "in": "header", "required": True}
        )
        self.assertEqual(
            [(c.kind, c.method) for c in diff_openapi(BASE, candidate).changes],
            [("required_parameter_added", "get"), ("required_parameter_added", "delete")],
        )

    def test_parameter_enum_narrowed(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][1]["schema"]["enum"] = ["asc"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [("enum_narrowed", BREAKING, "/users", "get", "parameter[query:sort]")],
        )
        self.assertIn("'desc'", result.changes[0].detail)


class TestRequestBody(unittest.TestCase):
    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = _candidate()
        _post_body(candidate)["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(
            _summary(result),
            [("optional_request_field_added", NON_BREAKING, "/users", "post",
              "request[application/json].nickname")],
        )

    def test_new_required_field(self) -> None:
        candidate = _candidate()
        body = _post_body(candidate)
        body["properties"]["email"] = {"type": "string"}
        body["required"].append("email")
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("required_request_field_added", BREAKING, "/users", "post",
              "request[application/json].email")],
        )

    def test_body_became_required(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("request_body_became_required", BREAKING, "/users", "post", "request")],
        )

    def test_type_change(self) -> None:
        candidate = _candidate()
        _post_body(candidate)["properties"]["name"] = {"type": "integer"}
        self.assertEqual(
            [(c.kind, c.severity) for c in diff_openapi(BASE, candidate).changes],
            [("type_changed", BREAKING)],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_became_required(self) -> None:
        candidate = _candidate()
        _post_body(candidate)["properties"]["address"]["required"] = ["zip"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("request_field_became_required", BREAKING, "/users", "post",
              "request[application/json].address.zip")],
        )

    def test_nested_optional_field_added(self) -> None:
        candidate = _candidate()
        _post_body(candidate)["properties"]["address"]["properties"]["country"] = {
            "type": "string"
        }
        result = diff_openapi(BASE, candidate)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(
            [c.location for c in result.changes],
            ["request[application/json].address.country"],
        )

    def test_nested_response_property_removed_through_array_items(self) -> None:
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"][
            "avatar"
        ]
        result = diff_openapi(BASE, candidate)
        self.assertTrue(result.has_breaking_changes)
        self.assertIn(
            ("response_property_removed", BREAKING, "/users", "get",
             "response[200][application/json][].profile.avatar"),
            _summary(result),
        )

    def test_nested_response_property_added_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"][
            "url"
        ] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual({c.kind for c in result.changes}, {"response_property_added"})

    def test_response_enum_widened_is_breaking_narrowed_is_not(self) -> None:
        widened = _candidate()
        widened["components"]["schemas"]["User"]["properties"]["role"]["enum"].append("guest")
        self.assertEqual(
            {(c.kind, c.severity) for c in diff_openapi(BASE, widened).changes},
            {("enum_widened", BREAKING)},
        )
        narrowed = _candidate()
        narrowed["components"]["schemas"]["User"]["properties"]["role"]["enum"] = ["admin"]
        result = diff_openapi(BASE, narrowed)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual({c.kind for c in result.changes}, {"enum_narrowed"})

    def test_recursive_schema_terminates(self) -> None:
        ref = {"$ref": "#/components/schemas/Node"}

        def spec(extra):
            node = {"type": "object", "properties": {"child": ref, **extra}}
            return {
                "paths": {"/tree": {"get": {"responses": {"200": _json(ref)}}}},
                "components": {"schemas": {"Node": node}},
            }

        result = diff_openapi(spec({"label": {"type": "string"}}), spec({}))
        self.assertEqual(
            [c.location for c in result.changes],
            ["response[200][application/json].label"],
        )


class TestOrderingAndVerdict(unittest.TestCase):
    def _mixed_candidate(self):
        candidate = _candidate()
        del candidate["paths"]["/health"]
        candidate["paths"]["/metrics"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users"]["patch"] = {}
        _post_body(candidate)["properties"]["nickname"] = {"type": "string"}
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "page", "in": "query", "required": True}
        )
        return candidate

    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = self._mixed_candidate()
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [
                ("path_removed", BREAKING, "/health", None, ""),
                ("path_added", NON_BREAKING, "/metrics", None, ""),
                ("required_parameter_added", BREAKING, "/users", "get", "parameter[query:page]"),
                ("optional_request_field_added", NON_BREAKING, "/users", "post",
                 "request[application/json].nickname"),
                ("operation_added", NON_BREAKING, "/users", "patch", ""),
            ],
        )
        reordered = dict(reversed(list(candidate["paths"].items())))
        self.assertEqual(diff_openapi(BASE, {**candidate, "paths": reordered}), result)

    def test_verdict_and_serialisation(self) -> None:
        result = diff_openapi(BASE, self._mixed_candidate())
        self.assertIs(result.has_breaking_changes, True)
        self.assertEqual(len(result.breaking_changes), 2)
        payload = result.to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(payload["changes"][0], ApiChange(
            "path_removed", BREAKING, "/health", None, "", "path /health was removed"
        ).to_dict())


if __name__ == "__main__":
    unittest.main()
