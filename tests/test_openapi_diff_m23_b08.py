import copy
import unittest

from repo_ready.openapi_diff_m23_b08 import OpenApiChange, OpenApiDiff, compare_openapi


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
                    "200": _json(
                        {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "integer"},
                                    "name": {"type": "string"},
                                },
                            },
                        }
                    )
                },
            },
            "post": {
                "requestBody": _json({"$ref": "#/components/schemas/NewUser"}),
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _json({"$ref": "#/components/schemas/User"})}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    },
    components={
        "schemas": {
            "NewUser": {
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
            },
            "User": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "profile": {
                        "type": "object",
                        "properties": {"email": {"type": "string"}, "bio": {"type": "string"}},
                    },
                },
            },
        }
    },
)


def _records(diff):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in diff.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        diff = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_empty_documents(self) -> None:
        self.assertEqual(compare_openapi({}, {"paths": {}}).changes, ())

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi(BASE, ["not", "a", "spec"])


class TestEndpoints(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(_records(diff), [("/health", None, "", "path_removed", True)])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff), [("/users/{id}", "delete", "", "operation_removed", True)]
        )

    def test_added_endpoints_are_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/teams"] = {"get": {}}
        candidate["paths"]["/health"]["head"] = {}
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                ("/health", "head", "", "operation_added", False),
                ("/teams", None, "", "path_added", False),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True}
        )
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "get", "parameters.header.X-Tenant", "required_parameter_added", True)],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [("/users", "get", "parameters.query.limit", "parameter_became_required", True)],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "get", "parameters.query.q", "optional_parameter_added", False)],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_new_path_parameter_is_always_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/health"]["get"]["parameters"] = [{"name": "zone", "in": "path"}]
        self.assertTrue(compare_openapi(BASE, candidate).has_breaking_changes)

    def test_narrowed_parameter_enum_is_breaking(self) -> None:
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"enum": [10, 50, 100]}
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"enum": [10, 50]}
        self.assertEqual(
            _records(compare_openapi(base, candidate)),
            [("/users", "get", "parameters.query.limit", "enum_narrowed", True)],
        )


class TestRequestSchemas(unittest.TestCase):
    def _new_user(self, document):
        return document["components"]["schemas"]["NewUser"]

    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._new_user(candidate)["properties"]["nickname"] = {"type": "string"}
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                (
                    "/users", "post", "request.application/json.nickname",
                    "request_optional_field_added", False,
                )
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_new_required_field_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = self._new_user(candidate)
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [
                (
                    "/users", "post", "request.application/json.email",
                    "request_required_field_added", True,
                )
            ],
        )

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._new_user(candidate)["required"].append("role")
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [
                (
                    "/users", "post", "request.application/json.role",
                    "request_field_became_required", True,
                )
            ],
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        narrowed = copy.deepcopy(BASE)
        self._new_user(narrowed)["properties"]["role"]["enum"] = ["admin", "member"]
        self.assertEqual(
            _records(compare_openapi(BASE, narrowed)),
            [("/users", "post", "request.application/json.role", "enum_narrowed", True)],
        )
        widened = copy.deepcopy(BASE)
        self._new_user(widened)["properties"]["role"]["enum"].append("owner")
        self.assertEqual(
            _records(compare_openapi(BASE, widened)),
            [("/users", "post", "request.application/json.role", "enum_widened", False)],
        )

    def test_nested_required_field_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        address = self._new_user(candidate)["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        address["properties"]["street"] = {"type": "string"}
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [
                (
                    "/users", "post", "request.application/json.address.street",
                    "request_optional_field_added", False,
                ),
                (
                    "/users", "post", "request.application/json.address.zip",
                    "request_required_field_added", True,
                ),
            ],
        )

    def test_type_change_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._new_user(candidate)["properties"]["address"] = {"type": "string"}
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [("/users", "post", "request.application/json.address", "type_changed", True)],
        )

    def test_recursive_schema_terminates(self) -> None:
        base = _spec(
            {"/nodes": {"post": {"requestBody": _json({"$ref": "#/components/schemas/Node"})}}},
            components={
                "schemas": {
                    "Node": {
                        "type": "object",
                        "properties": {"child": {"$ref": "#/components/schemas/Node"}},
                    }
                }
            },
        )
        self.assertEqual(compare_openapi(base, copy.deepcopy(base)).changes, ())


class TestResponses(unittest.TestCase):
    def test_removed_status_code_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [
                ("/users", "post", "responses.400", "response_status_removed", True),
                ("/users", "post", "responses.409", "response_status_added", False),
            ],
        )

    def test_removed_nested_response_property_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["bio"]
        profile["properties"]["avatar"] = {"type": "string"}
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                (
                    "/users/{id}", "get", "responses.200.application/json.profile.avatar",
                    "response_property_added", False,
                ),
                (
                    "/users/{id}", "get", "responses.200.application/json.profile.bio",
                    "response_property_removed", True,
                ),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_array_item_property_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        items = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["items"]
        del items["properties"]["name"]
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [
                (
                    "/users", "get", "responses.200.application/json[].name",
                    "response_property_removed", True,
                )
            ],
        )


class TestOrderingAndSerialisation(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "page", "in": "query", "required": True}
        )
        candidate["paths"]["/users"]["post"]["responses"].pop("201")
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            [(c.path, c.method, c.location) for c in diff.changes],
            [
                ("/health", None, ""),
                ("/users", "get", "parameters.query.page"),
                ("/users", "post", "responses.201"),
                ("/users/{id}", "delete", ""),
            ],
        )
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(candidate["paths"].items())))
        self.assertEqual(compare_openapi(BASE, reordered), diff)

    def test_to_dict_and_breaking_changes(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        candidate["paths"]["/teams"] = {"get": {}}
        diff = compare_openapi(BASE, candidate)
        self.assertIsInstance(diff, OpenApiDiff)
        self.assertEqual(
            diff.breaking_changes,
            (OpenApiChange("/health", None, "", "path_removed", True, "path /health was removed"),),
        )
        payload = diff.to_dict()
        self.assertIs(payload["has_breaking_changes"], True)
        self.assertEqual([c["kind"] for c in payload["changes"]], ["path_removed", "path_added"])


if __name__ == "__main__":
    unittest.main()
