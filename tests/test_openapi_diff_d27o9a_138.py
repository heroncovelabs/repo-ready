import copy
import unittest

from repo_ready.openapi_diff_d27o9a_138 import (
    BREAKING,
    NON_BREAKING,
    Change,
    OpenApiDiff,
    diff_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": {
                        "description": "ok",
                        **_json(
                            {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "id": {"type": "string"},
                                        "name": {"type": "string"},
                                    },
                                },
                            }
                        ),
                    }
                },
            },
            "post": {
                "requestBody": _json(
                    {
                        "type": "object",
                        "required": ["name"],
                        "properties": {
                            "name": {"type": "string"},
                            "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                            "address": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                            },
                        },
                    }
                ),
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    }
)


def _records(result):
    return [(c.kind, c.severity, c.path, c.method, c.location) for c in result.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        result = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result, OpenApiDiff(()))
        self.assertFalse(result.has_breaking_changes)

    def test_missing_paths(self) -> None:
        self.assertEqual(diff_openapi({}, {"paths": {}}).changes, ())

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_records(result), [("path_removed", BREAKING, "/health", "", "")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("operation_removed", BREAKING, "/users/{id}", "delete", "")],
        )

    def test_removed_response_status(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("response_status_removed", BREAKING, "/users", "post", "response 400")],
        )

    def test_removed_nested_response_property(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        del schema["items"]["properties"]["name"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                (
                    "response_property_removed",
                    BREAKING,
                    "/users",
                    "get",
                    "response 200 application/json [].name",
                )
            ],
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/health"]["get"]["parameters"] = [
            {"name": "X-Probe", "in": "header", "required": True}
        ]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(result),
            [("required_parameter_added", BREAKING, "/health", "get", "parameter header:X-Probe")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("required_parameter_added", BREAKING, "/users", "get", "parameter query:limit")],
        )

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/health"]["get"]["parameters"] = [{"name": "verbose", "in": "query"}]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(result),
            [("optional_parameter_added", NON_BREAKING, "/health", "get", "parameter query:verbose")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_ref_parameter_resolved(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["components"] = {
            "parameters": {"Tenant": {"name": "tenant", "in": "query", "required": True}}
        }
        candidate["paths"]["/health"]["get"]["parameters"] = [
            {"$ref": "#/components/parameters/Tenant"}
        ]
        self.assertEqual(
            [c.kind for c in diff_openapi(BASE, candidate).changes], ["required_parameter_added"]
        )


class TestRequestSchemas(unittest.TestCase):
    def _post_schema(self, document):
        return document["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]

    def test_additive_optional_field_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(result),
            [
                (
                    "request_field_added",
                    NON_BREAKING,
                    "/users",
                    "post",
                    "requestBody application/json .nickname",
                )
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_field_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = self._post_schema(candidate)
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                (
                    "request_field_required",
                    BREAKING,
                    "/users",
                    "post",
                    "requestBody application/json .email",
                )
            ],
        )

    def test_nested_field_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        address = self._post_schema(candidate)["properties"]["address"]
        address["required"] = ["city"]
        address["properties"]["zip"] = {"type": "string"}
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                (
                    "request_field_required",
                    BREAKING,
                    "/users",
                    "post",
                    "requestBody application/json .address.city",
                ),
                (
                    "request_field_added",
                    NON_BREAKING,
                    "/users",
                    "post",
                    "requestBody application/json .address.zip",
                ),
            ],
        )

    def test_narrowed_enum_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._post_schema(candidate)["properties"]["role"]["enum"] = ["admin", "member"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(result),
            [("enum_narrowed", BREAKING, "/users", "post", "requestBody application/json .role")],
        )
        self.assertIn('"guest"', result.changes[0].message)

    def test_widened_enum_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._post_schema(candidate)["properties"]["role"]["enum"].append("owner")
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("enum_widened", NON_BREAKING, "/users", "post", "requestBody application/json .role")],
        )

    def test_nested_ref_schemas_are_compared(self) -> None:
        def with_ref(document, city_required):
            document = copy.deepcopy(document)
            address = {"type": "object", "properties": {"city": {"type": "string"}}}
            if city_required:
                address["required"] = ["city"]
            document["components"] = {"schemas": {"Address": address}}
            self._post_schema(document)["properties"]["address"] = {
                "$ref": "#/components/schemas/Address"
            }
            return document

        self.assertEqual(
            [c.location for c in diff_openapi(with_ref(BASE, False), with_ref(BASE, True)).changes],
            ["requestBody application/json .address.city"],
        )

    def test_recursive_schema_terminates(self) -> None:
        def recursive(document):
            document = copy.deepcopy(document)
            document["components"] = {
                "schemas": {
                    "Node": {
                        "type": "object",
                        "properties": {"child": {"$ref": "#/components/schemas/Node"}},
                    }
                }
            }
            self._post_schema(document)["properties"]["tree"] = {"$ref": "#/components/schemas/Node"}
            return document

        self.assertEqual(diff_openapi(recursive(BASE), recursive(BASE)).changes, ())


class TestAdditionsAndOrdering(unittest.TestCase):
    def test_additions_are_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/teams"] = {"get": {}}
        candidate["paths"]["/health"]["head"] = {}
        candidate["paths"]["/health"]["get"]["responses"]["503"] = {"description": "down"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(result),
            [
                ("response_status_added", NON_BREAKING, "/health", "get", "response 503"),
                ("operation_added", NON_BREAKING, "/health", "head", ""),
                ("path_added", NON_BREAKING, "/teams", "", ""),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        candidate["paths"]["/zones"] = {"get": {}}
        first = diff_openapi(BASE, candidate)
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(candidate["paths"].items())))
        self.assertEqual(first, diff_openapi(BASE, reordered))
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertTrue(all(isinstance(c, Change) for c in first.changes))
        self.assertTrue(first.has_breaking_changes)


if __name__ == "__main__":
    unittest.main()
