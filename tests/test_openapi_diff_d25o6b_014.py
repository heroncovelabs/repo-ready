import copy
import unittest

from repo_ready.openapi_diff_d25o6b_014 import (
    BREAKING,
    NON_BREAKING,
    OpenApiDiff,
    compare_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [
                    {"name": "limit", "in": "query"},
                    {"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}},
                ],
                "responses": {
                    "200": {
                        "content": {
                            "application/json": {
                                "schema": {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
                            }
                        }
                    }
                },
            },
            "post": {
                "requestBody": {
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "required": ["name"],
                                "properties": {
                                    "name": {"type": "string"},
                                    "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                                    "address": {
                                        "type": "object",
                                        "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                                    },
                                },
                            }
                        }
                    }
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    },
    components={
        "schemas": {
            "User": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "email": {"type": "string"},
                    "profile": {"type": "object", "properties": {"bio": {"type": "string"}}},
                },
            }
        }
    },
)


def _kinds(diff: OpenApiDiff):
    return [(change.path, change.method, change.location, change.kind) for change in diff.changes]


class TestIdentical(unittest.TestCase):
    def test_no_changes(self) -> None:
        diff = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_endpoint_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(diff), [("/health", None, "", "endpoint_removed")])
        self.assertEqual(diff.changes[0].severity, BREAKING)
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(diff), [("/users/{id}", "delete", "", "method_removed")])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(diff), [("/users", "post", "response.400", "response_status_removed")])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_nested_response_property_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"]["bio"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [("/users", "get", "response.200.application/json[].profile.bio", "response_property_removed")],
        )
        self.assertTrue(diff.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(diff), [("/users", "get", "header.tenant", "required_parameter_added")])
        self.assertTrue(diff.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(diff), [("/users", "get", "query.limit", "required_parameter_added")])
        self.assertIn("now requires", diff.changes[0].message)

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(diff), [("/users", "get", "query.q", "optional_parameter_added")])
        self.assertFalse(diff.has_breaking_changes)

    def test_narrowed_parameter_enum_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][1]["schema"]["enum"] = ["asc"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(diff), [("/users", "get", "query.sort", "enum_narrowed")])
        self.assertTrue(diff.has_breaking_changes)


class TestRequestSchema(unittest.TestCase):
    def _body(self, spec):
        return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]

    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._body(candidate)["properties"]["nickname"] = {"type": "string"}
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [("/users", "post", "request.application/json.nickname", "optional_request_field_added")],
        )
        self.assertEqual(diff.changes[0].severity, NON_BREAKING)
        self.assertFalse(diff.has_breaking_changes)

    def test_new_required_field_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        body = self._body(candidate)
        body["properties"]["email"] = {"type": "string"}
        body["required"].append("email")
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [("/users", "post", "request.application/json.email", "required_request_field_added")],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_nested_field_becoming_required_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._body(candidate)["properties"]["address"]["required"] = ["zip"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [("/users", "post", "request.application/json.address.zip", "required_request_field_added")],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_required_field_inside_new_optional_object_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._body(candidate)["properties"]["meta"] = {
            "type": "object",
            "required": ["source"],
            "properties": {"source": {"type": "string"}},
        }
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [("/users", "post", "request.application/json.meta", "optional_request_field_added")],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_enum_narrowed_and_widened(self) -> None:
        narrowed = copy.deepcopy(BASE)
        self._body(narrowed)["properties"]["role"]["enum"] = ["admin", "member"]
        diff = compare_openapi(BASE, narrowed)
        self.assertEqual(
            _kinds(diff), [("/users", "post", "request.application/json.role", "enum_narrowed")]
        )
        self.assertIn("'guest'", diff.changes[0].message)
        self.assertTrue(diff.has_breaking_changes)

        widened = copy.deepcopy(BASE)
        self._body(widened)["properties"]["role"]["enum"].append("owner")
        diff = compare_openapi(BASE, widened)
        self.assertEqual(
            _kinds(diff), [("/users", "post", "request.application/json.role", "enum_widened")]
        )
        self.assertFalse(diff.has_breaking_changes)


class TestAdditiveChanges(unittest.TestCase):
    def test_added_endpoint_method_status_and_property(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/teams"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/health"]["head"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        candidate["components"]["schemas"]["User"]["properties"]["avatar"] = {"type": "string"}
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/health", "head", "", "method_added"),
                ("/teams", None, "", "endpoint_added"),
                ("/users", "get", "response.200.application/json[].avatar", "response_property_added"),
                ("/users", "post", "response.409", "response_status_added"),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)


class TestDeterminism(unittest.TestCase):
    def test_changes_are_sorted_regardless_of_key_order(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        self._body_of(candidate)["properties"]["nickname"] = {"type": "string"}
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))

        first = compare_openapi(BASE, candidate)
        second = compare_openapi(BASE, reordered)
        self.assertEqual(first, second)
        self.assertEqual(
            _kinds(first),
            [
                ("/health", None, "", "endpoint_removed"),
                ("/users", "get", "header.tenant", "required_parameter_added"),
                ("/users", "post", "request.application/json.nickname", "optional_request_field_added"),
                ("/users/{id}", "delete", "", "method_removed"),
            ],
        )
        self.assertEqual([change.to_dict()["kind"] for change in first.breaking_changes], [
            "endpoint_removed", "required_parameter_added", "method_removed",
        ])

    @staticmethod
    def _body_of(spec):
        return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]


class TestInputValidation(unittest.TestCase):
    def test_non_mapping_document_raises(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi(BASE, ["not", "a", "spec"])

    def test_unresolved_ref_raises(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["components"]["schemas"]["User"]
        with self.assertRaises(ValueError):
            compare_openapi(BASE, candidate)


if __name__ == "__main__":
    unittest.main()
