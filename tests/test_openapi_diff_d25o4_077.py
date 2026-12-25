import copy
import random
import unittest

from repo_ready.openapi_diff_d25o4_077 import (
    BREAKING,
    NON_BREAKING,
    ApiChange,
    OpenApiDiff,
    diff_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    # Copy so no two operations share a schema object, even after deepcopy.
    return {"content": {"application/json": {"schema": copy.deepcopy(schema)}}}


USER = {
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

BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {"200": _json({"type": "array", "items": USER})},
            },
            "post": {
                "requestBody": _json(USER),
                "responses": {"201": _json(USER), "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _json({"$ref": "#/components/schemas/User"})}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    },
    components={"schemas": {"User": copy.deepcopy(USER)}},
)


def _summary(result):
    return [(c.severity, c.kind, c.path, c.method, c.location) for c in result.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        result = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_missing_paths(self) -> None:
        self.assertEqual(diff_openapi({}, {}).changes, ())

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)


class TestEndpoints(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(result), [(BREAKING, "endpoint_removed", "/health", "", "")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [(BREAKING, "method_removed", "/users/{id}", "delete", "")],
        )

    def test_added_path_and_method_are_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/teams"] = {"get": {}}
        candidate["paths"]["/health"]["head"] = {}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [
                (NON_BREAKING, "method_added", "/health", "head", ""),
                (NON_BREAKING, "endpoint_added", "/teams", "", ""),
            ],
        )
        self.assertFalse(result.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [(BREAKING, "required_parameter_added", "/users", "get", "parameter.header.tenant")],
        )

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [(BREAKING, "parameter_became_required", "/users", "get", "parameter.query.limit")],
        )

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [(NON_BREAKING, "optional_parameter_added", "/users", "get", "parameter.query.q")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_path_level_parameter_applies_to_every_method(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["parameters"].append(
            {"name": "v", "in": "query", "required": True}
        )
        self.assertEqual(
            [(c.method, c.kind) for c in diff_openapi(BASE, candidate).changes],
            [("get", "required_parameter_added"), ("delete", "required_parameter_added")],
        )

    def test_parameter_enum_narrowed_is_breaking(self) -> None:
        base = _spec({"/x": {"get": {"parameters": [
            {"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}
        ]}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/x"]["get"]["parameters"][0]["schema"]["enum"] = ["asc"]
        self.assertEqual(
            _summary(diff_openapi(base, candidate)),
            [(BREAKING, "enum_narrowed", "/x", "get", "parameter.query.sort")],
        )


class TestRequestBody(unittest.TestCase):
    def _post_schema(self, document):
        return document["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]

    def test_additive_optional_field_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [(NON_BREAKING, "request_property_added", "/users", "post",
              "request.application/json.nickname")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_field_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = self._post_schema(candidate)
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [(BREAKING, "request_property_added_required", "/users", "post",
              "request.application/json.email")],
        )

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._post_schema(candidate)["required"].append("role")
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [(BREAKING, "request_property_became_required", "/users", "post",
              "request.application/json.role")],
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        narrowed = copy.deepcopy(BASE)
        self._post_schema(narrowed)["properties"]["role"]["enum"] = ["admin", "member"]
        self.assertEqual(
            _summary(diff_openapi(BASE, narrowed)),
            [(BREAKING, "enum_narrowed", "/users", "post", "request.application/json.role")],
        )
        widened = copy.deepcopy(BASE)
        self._post_schema(widened)["properties"]["role"]["enum"].append("owner")
        self.assertFalse(diff_openapi(BASE, widened).has_breaking_changes)

    def test_nested_required_field_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        address = self._post_schema(candidate)["properties"]["address"]
        address["properties"]["country"] = {"type": "string"}
        address["required"] = ["country"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [(BREAKING, "request_property_added_required", "/users", "post",
              "request.application/json.address.country")],
        )

    def test_nested_type_change_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._post_schema(candidate)["properties"]["address"]["properties"]["zip"] = {
            "type": "integer"
        }
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [(BREAKING, "type_changed", "/users", "post", "request.application/json.address.zip")],
        )


class TestResponses(unittest.TestCase):
    def test_removed_status_code_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "dup"}
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                (BREAKING, "response_status_removed", "/users", "post", "response.400"),
                (NON_BREAKING, "response_status_added", "/users", "post", "response.409"),
            ],
        )

    def test_integer_status_codes_match_strings(self) -> None:
        candidate = copy.deepcopy(BASE)
        responses = candidate["paths"]["/health"]["get"]["responses"]
        responses[200] = responses.pop("200")
        self.assertEqual(diff_openapi(BASE, candidate).changes, ())

    def test_removed_nested_array_property_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        item = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"]["schema"]["items"]
        del item["properties"]["address"]["properties"]["city"]
        item["properties"]["avatar"] = {"type": "string"}
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                (BREAKING, "response_property_removed", "/users", "get",
                 "response.200.application/json[].address.city"),
                (NON_BREAKING, "response_property_added", "/users", "get",
                 "response.200.application/json[].avatar"),
            ],
        )

    def test_removed_property_behind_ref_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["components"]["schemas"]["User"]["properties"]["role"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [(BREAKING, "response_property_removed", "/users/{id}", "get",
              "response.200.application/json.role")],
        )

    def test_recursive_schema_terminates(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _spec(
            {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}},
        )
        self.assertEqual(diff_openapi(base, copy.deepcopy(base)).changes, ())


class TestOrdering(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        candidate["paths"]["/users/{id}"]["patch"] = {}
        first = diff_openapi(BASE, candidate)

        shuffled = copy.deepcopy(candidate)
        keys = list(shuffled["paths"])
        random.Random(7).shuffle(keys)
        shuffled["paths"] = {key: shuffled["paths"][key] for key in keys}
        self.assertEqual(diff_openapi(BASE, shuffled), first)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in first.changes],
            [
                ("/health", "", "endpoint_removed"),
                ("/users", "get", "parameter_became_required"),
                ("/users", "post", "response_status_removed"),
                ("/users/{id}", "patch", "method_added"),
            ],
        )
        self.assertIsInstance(first, OpenApiDiff)
        self.assertTrue(all(isinstance(c, ApiChange) for c in first.changes))
        self.assertEqual(len(first.breaking) + len(first.non_breaking), len(first.changes))
        self.assertEqual(first.changes[0].to_dict()["kind"], "endpoint_removed")


if __name__ == "__main__":
    unittest.main()
