import copy
import unittest

from repo_ready.openapi_diff_d26o7a_038 import (
    ChangeRecord,
    OpenApiComparison,
    compare_openapi,
)

USER_SCHEMA = {
    "type": "object",
    "required": ["id"],
    "properties": {
        "id": {"type": "integer"},
        "name": {"type": "string"},
        "role": {"type": "string", "enum": ["admin", "member", "guest"]},
    },
}
NEW_USER_SCHEMA = {
    "type": "object",
    "required": ["name"],
    "properties": {
        "name": {"type": "string"},
        "role": {"type": "string", "enum": ["admin", "member"]},
        "address": {"type": "object", "properties": {"zip": {"type": "string"}}},
    },
}


def _json(schema):
    return {"application/json": {"schema": schema}}


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {
                    "200": {
                        "description": "ok",
                        "content": _json({"type": "array", "items": {"$ref": "#/components/schemas/User"}}),
                    }
                },
            },
            "post": {
                "requestBody": {
                    "required": True,
                    "content": _json({"$ref": "#/components/schemas/NewUser"}),
                },
                "responses": {
                    "201": {
                        "description": "created",
                        "content": _json({"$ref": "#/components/schemas/User"}),
                    }
                },
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "integer"}}],
            "get": {
                "responses": {
                    "200": {
                        "description": "ok",
                        "content": _json({"$ref": "#/components/schemas/User"}),
                    }
                }
            },
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    },
    components={"schemas": {"User": USER_SCHEMA, "NewUser": NEW_USER_SCHEMA}},
)


def _at(report, path, method):
    """Summary of the changes to one operation, which shares schemas with others."""
    return [row for row in _summary(report) if row[2] == path and row[3] == method]


def _mutate(change):
    document = copy.deepcopy(BASE)
    change(document)
    return document


def _summary(report):
    return [
        (c.kind, c.breaking, c.path, c.method, c.location, c.status, c.subject)
        for c in report.changes
    ]


def _users_get(document):
    return document["paths"]["/users"]["get"]


def _users_post(document):
    return document["paths"]["/users"]["post"]


def _user_schema(document):
    return document["components"]["schemas"]["User"]


def _new_user_schema(document):
    return document["components"]["schemas"]["NewUser"]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        report = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestPathsAndMethods(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        candidate = _mutate(lambda d: d["paths"].pop("/health"))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("path_removed", True, "/health", None, None, None, "")])
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_is_not_breaking(self) -> None:
        candidate = _mutate(lambda d: d["paths"].update({"/ping": {"get": {"responses": {"200": {"description": "ok"}}}}}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("path_added", False, "/ping", None, None, None, "")])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        candidate = _mutate(lambda d: d["paths"]["/users/{id}"].pop("delete"))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("operation_removed", True, "/users/{id}", "delete", None, None, "")])

    def test_added_method_is_not_breaking(self) -> None:
        candidate = _mutate(lambda d: d["paths"]["/health"].update(
            {"put": {"responses": {"200": {"description": "ok"}}}}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("operation_added", False, "/health", "put", None, None, "")])
        self.assertFalse(report.has_breaking_changes)

    def test_path_level_parameters_apply_to_every_method(self) -> None:
        candidate = _mutate(lambda d: d["paths"]["/users/{id}"]["parameters"].append(
            {"name": "v", "in": "header", "required": True}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [("required_parameter_added", True, "/users/{id}", "get", "header", None, "v"),
             ("required_parameter_added", True, "/users/{id}", "delete", "header", None, "v")],
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = _mutate(lambda d: _users_get(d)["parameters"].append(
            {"name": "page", "in": "query", "required": True}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("required_parameter_added", True, "/users", "get", "query", None, "page")])

    def test_optional_parameter_that_became_required_is_breaking(self) -> None:
        candidate = _mutate(lambda d: _users_get(d)["parameters"][0].update({"required": True}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("parameter_required", True, "/users", "get", "query", None, "limit")])

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = _mutate(lambda d: _users_get(d)["parameters"].append({"name": "sort", "in": "query"}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("parameter_added", False, "/users", "get", "query", None, "sort")])
        self.assertFalse(report.has_breaking_changes)

    def test_parameter_that_became_optional_is_not_breaking(self) -> None:
        base = _mutate(lambda d: _users_get(d)["parameters"][0].update({"required": True}))
        report = compare_openapi(base, BASE)
        self.assertEqual(_summary(report), [("parameter_optional", False, "/users", "get", "query", None, "limit")])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_parameter_is_not_breaking(self) -> None:
        candidate = _mutate(lambda d: _users_get(d).update({"parameters": []}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("parameter_removed", False, "/users", "get", "query", None, "limit")])
        self.assertFalse(report.has_breaking_changes)

    def test_parameter_type_change_is_breaking(self) -> None:
        candidate = _mutate(lambda d: _users_get(d)["parameters"][0].update({"schema": {"type": "string"}}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("type_changed", True, "/users", "get", "query", None, "limit")])

    def test_parameter_gained_enum_is_breaking(self) -> None:
        candidate = _mutate(lambda d: _users_get(d)["parameters"][0]["schema"].update({"enum": [1, 2]}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("enum_added", True, "/users", "get", "query", None, "limit")])


class TestRequestAndResponseFields(unittest.TestCase):
    def test_new_required_request_field_is_breaking(self) -> None:
        candidate = _mutate(lambda d: _new_user_schema(d)["required"].append("email") or
                            _new_user_schema(d)["properties"].update({"email": {"type": "string"}}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("required_field_added", True, "/users", "post", "requestBody", None, "email")])

    def test_request_field_that_became_required_is_breaking(self) -> None:
        candidate = _mutate(lambda d: _new_user_schema(d)["required"].append("role"))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("field_required", True, "/users", "post", "requestBody", None, "role")])

    def test_new_optional_request_field_is_not_breaking(self) -> None:
        candidate = _mutate(lambda d: _new_user_schema(d)["properties"].update({"nickname": {"type": "string"}}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("field_added", False, "/users", "post", "requestBody", None, "nickname")])
        self.assertFalse(report.has_breaking_changes)

    def test_request_field_that_became_optional_is_not_breaking(self) -> None:
        candidate = _mutate(lambda d: _new_user_schema(d)["required"].remove("name"))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("field_optional", False, "/users", "post", "requestBody", None, "name")])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_request_field_is_not_breaking(self) -> None:
        candidate = _mutate(lambda d: _new_user_schema(d)["properties"].pop("role"))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("field_removed", False, "/users", "post", "requestBody", None, "role")])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_property_is_breaking(self) -> None:
        candidate = _mutate(lambda d: _user_schema(d)["properties"].pop("name"))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_at(report, "/users/{id}", "get"),
                         [("field_removed", True, "/users/{id}", "get", "response", "200", "name")])
        self.assertTrue(report.has_breaking_changes)

    def test_response_property_that_became_optional_is_breaking(self) -> None:
        candidate = _mutate(lambda d: _user_schema(d)["required"].remove("id"))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_at(report, "/users/{id}", "get"),
                         [("field_optional", True, "/users/{id}", "get", "response", "200", "id")])

    def test_response_property_that_became_required_is_not_breaking(self) -> None:
        candidate = _mutate(lambda d: _user_schema(d)["required"].append("name"))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_at(report, "/users/{id}", "get"),
                         [("field_required", False, "/users/{id}", "get", "response", "200", "name")])
        self.assertFalse(report.has_breaking_changes)

    def test_type_change_on_request_field_is_breaking(self) -> None:
        candidate = _mutate(lambda d: _new_user_schema(d)["properties"]["name"].update({"type": "integer"}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("type_changed", True, "/users", "post", "requestBody", None, "name")])

    def test_type_change_on_response_field_is_breaking(self) -> None:
        candidate = _mutate(lambda d: _user_schema(d)["properties"]["id"].update({"type": "string"}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_at(report, "/users/{id}", "get"),
                         [("type_changed", True, "/users/{id}", "get", "response", "200", "id")])

    def test_removed_type_is_not_breaking(self) -> None:
        candidate = _mutate(lambda d: _user_schema(d)["properties"]["name"].pop("type"))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_at(report, "/users/{id}", "get"),
                         [("type_changed", False, "/users/{id}", "get", "response", "200", "name")])
        self.assertFalse(report.has_breaking_changes)

    def test_request_enum_gained_value_is_not_breaking(self) -> None:
        candidate = _mutate(lambda d: _new_user_schema(d)["properties"]["role"]["enum"].append("guest"))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("enum_value_added", False, "/users", "post", "requestBody", None, "role")])
        self.assertFalse(report.has_breaking_changes)

    def test_request_enum_removed_altogether_is_not_breaking(self) -> None:
        candidate = _mutate(lambda d: _new_user_schema(d)["properties"]["role"].pop("enum"))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("enum_removed", False, "/users", "post", "requestBody", None, "role")])
        self.assertFalse(report.has_breaking_changes)

    def test_request_enum_added_to_field_without_one_is_breaking(self) -> None:
        candidate = _mutate(lambda d: _new_user_schema(d)["properties"]["name"].update({"enum": ["a"]}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("enum_added", True, "/users", "post", "requestBody", None, "name")])

    def test_request_enum_narrowed_is_breaking(self) -> None:
        candidate = _mutate(lambda d: _new_user_schema(d)["properties"]["role"]["enum"].remove("member"))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("enum_value_removed", True, "/users", "post", "requestBody", None, "role")])

    def test_response_enum_narrowed_is_breaking(self) -> None:
        candidate = _mutate(lambda d: _user_schema(d)["properties"]["role"]["enum"].remove("guest"))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_at(report, "/users/{id}", "get"),
                         [("enum_value_removed", True, "/users/{id}", "get", "response", "200", "role")])

    def test_response_enum_added_to_field_without_one_is_breaking(self) -> None:
        candidate = _mutate(lambda d: _user_schema(d)["properties"]["name"].update({"enum": ["x"]}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_at(report, "/users/{id}", "get"),
                         [("enum_added", True, "/users/{id}", "get", "response", "200", "name")])

    def test_response_enum_gained_value_is_not_breaking(self) -> None:
        candidate = _mutate(lambda d: _user_schema(d)["properties"]["role"]["enum"].append("owner"))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_at(report, "/users/{id}", "get"),
                         [("enum_value_added", False, "/users/{id}", "get", "response", "200", "role")])
        self.assertFalse(report.has_breaking_changes)

    def test_response_enum_removed_altogether_is_not_breaking(self) -> None:
        candidate = _mutate(lambda d: _user_schema(d)["properties"]["role"].pop("enum"))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_at(report, "/users/{id}", "get"),
                         [("enum_removed", False, "/users/{id}", "get", "response", "200", "role")])
        self.assertFalse(report.has_breaking_changes)

    def test_added_response_property_is_not_breaking(self) -> None:
        candidate = _mutate(lambda d: _user_schema(d)["properties"].update({"email": {"type": "string"}}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_at(report, "/users/{id}", "get"),
                         [("field_added", False, "/users/{id}", "get", "response", "200", "email")])
        self.assertFalse(report.has_breaking_changes)


class TestRequestBodyAndResponses(unittest.TestCase):
    def test_request_body_that_became_required_is_breaking(self) -> None:
        base = _mutate(lambda d: _users_post(d)["requestBody"].update({"required": False}))
        report = compare_openapi(base, BASE)
        self.assertEqual(_summary(report), [("request_body_required", True, "/users", "post", "requestBody", None, "")])
        self.assertTrue(report.has_breaking_changes)

    def test_request_body_that_became_optional_is_not_breaking(self) -> None:
        candidate = _mutate(lambda d: _users_post(d)["requestBody"].update({"required": False}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("request_body_optional", False, "/users", "post", "requestBody", None, "")])
        self.assertFalse(report.has_breaking_changes)

    def test_request_body_added_as_required_is_breaking(self) -> None:
        base = _mutate(lambda d: _users_post(d).pop("requestBody"))
        report = compare_openapi(base, BASE)
        self.assertEqual(_summary(report), [("request_body_added", True, "/users", "post", "requestBody", None, "")])

    def test_request_body_removed_is_not_breaking(self) -> None:
        candidate = _mutate(lambda d: _users_post(d).pop("requestBody"))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("request_body_removed", False, "/users", "post", "requestBody", None, "")])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        candidate = _mutate(lambda d: d["paths"]["/users/{id}"]["delete"]["responses"].pop("204"))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("response_removed", True, "/users/{id}", "delete", "response", "204", "")])

    def test_added_response_status_is_not_breaking(self) -> None:
        candidate = _mutate(lambda d: d["paths"]["/users/{id}"]["delete"]["responses"].update(
            {"404": {"description": "missing"}}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("response_added", False, "/users/{id}", "delete", "response", "404", "")])
        self.assertFalse(report.has_breaking_changes)

    def test_media_type_added_or_removed_is_classified(self) -> None:
        candidate = _mutate(lambda d: _users_post(d)["requestBody"]["content"].update(
            {"application/xml": {"schema": {"type": "object"}}}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [("media_type_added", False, "/users", "post", "requestBody", None, "application/xml")],
        )
        reverse = compare_openapi(candidate, BASE)
        self.assertEqual(
            _summary(reverse),
            [("media_type_removed", True, "/users", "post", "requestBody", None, "application/xml")],
        )

    def test_response_media_type_added_is_not_breaking(self) -> None:
        candidate = _mutate(lambda d: d["paths"]["/health"]["get"]["responses"]["200"].update(
            {"content": _json({"type": "string"})}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("media_type_added", False, "/health", "get", "response", "200", "application/json")])
        self.assertFalse(report.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_type_change_is_breaking(self) -> None:
        candidate = _mutate(lambda d: _new_user_schema(d)["properties"]["address"]["properties"]["zip"].update(
            {"type": "integer"}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("type_changed", True, "/users", "post", "requestBody", None, "address.zip")])

    def test_nested_request_field_added_is_not_breaking(self) -> None:
        candidate = _mutate(lambda d: _new_user_schema(d)["properties"]["address"]["properties"].update(
            {"city": {"type": "string"}}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("field_added", False, "/users", "post", "requestBody", None, "address.city")])

    def test_nested_required_field_added_is_breaking(self) -> None:
        candidate = _mutate(lambda d: _new_user_schema(d)["properties"]["address"].update(
            {"required": ["zip", "city"], "properties": {
                "zip": {"type": "string"}, "city": {"type": "string"}}}))
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [
            ("required_field_added", True, "/users", "post", "requestBody", None, "address.city"),
            ("field_required", True, "/users", "post", "requestBody", None, "address.zip")])

    def test_nested_array_items_are_compared(self) -> None:
        candidate = _mutate(lambda d: _user_schema(d)["properties"].update(
            {"tags": {"type": "array", "items": {"type": "string", "enum": ["a", "b"]}}}))
        base = _mutate(lambda d: _user_schema(d)["properties"].update(
            {"tags": {"type": "array", "items": {"type": "string"}}}))
        report = compare_openapi(base, candidate)
        self.assertEqual(_at(report, "/users/{id}", "get"),
                         [("enum_added", True, "/users/{id}", "get", "response", "200", "tags[]")])

    def test_nested_response_field_removed_is_breaking(self) -> None:
        base = _mutate(lambda d: _user_schema(d)["properties"].update({"address": {
            "type": "object", "properties": {"zip": {"type": "string"}, "city": {"type": "string"}}}}))
        candidate = _mutate(lambda d: _user_schema(d)["properties"].update({"address": {
            "type": "object", "properties": {"zip": {"type": "string"}}}}))
        report = compare_openapi(base, candidate)
        self.assertEqual(_at(report, "/users/{id}", "get"),
                         [("field_removed", True, "/users/{id}", "get", "response", "200", "address.city")])

    def test_recursive_schema_terminates(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _spec({"/n": {"get": {"responses": {"200": {"description": "ok", "content": _json({"$ref": "#/components/schemas/Node"})}}}}},
                     components={"schemas": {"Node": node}})
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        candidate["components"]["schemas"]["Node"]["properties"]["child"] = {"$ref": "#/components/schemas/Node"}
        report = compare_openapi(base, candidate)
        self.assertEqual(_summary(report), [("field_added", False, "/n", "get", "response", "200", "label")])


class TestOrderingAndVerdict(unittest.TestCase):
    def test_changes_are_sorted_and_independent_of_key_order(self) -> None:
        candidate = _mutate(lambda d: (d["paths"].pop("/health"),
                                       d["paths"]["/users/{id}"].pop("delete"),
                                       _user_schema(d)["properties"].pop("name")))
        reversed_base = copy.deepcopy(BASE)
        reversed_base["paths"] = dict(reversed(list(reversed_base["paths"].items())))
        first = compare_openapi(BASE, candidate)
        second = compare_openapi(reversed_base, candidate)
        self.assertEqual(first.changes, second.changes)
        keys = [(c.path, c.method or "", c.status or "") for c in first.changes]
        self.assertEqual(keys, sorted(keys, key=lambda k: (k[0], ["get", "put", "post", "delete", "options", "head", "patch", "trace"].index(k[1]) if k[1] else -1, k[2])))

    def test_method_order_follows_http_methods(self) -> None:
        candidate = _mutate(lambda d: (d["paths"]["/users/{id}"].pop("get"),
                                       d["paths"]["/users/{id}"].pop("delete")))
        report = compare_openapi(BASE, candidate)
        self.assertEqual([c.method for c in report.changes], ["get", "delete"])

    def test_verdict_and_record_types(self) -> None:
        candidate = _mutate(lambda d: d["paths"].pop("/health"))
        report = compare_openapi(BASE, candidate)
        self.assertIsInstance(report, OpenApiComparison)
        self.assertIsInstance(report.changes[0], ChangeRecord)
        self.assertIs(report.has_breaking_changes, True)
        self.assertEqual(report.to_dict()["has_breaking_changes"], True)
        self.assertEqual(report.to_dict()["changes"][0]["kind"], "path_removed")

    def test_verdict_false_for_additive_only(self) -> None:
        candidate = _mutate(lambda d: _new_user_schema(d)["properties"].update({"nick": {"type": "string"}}))
        report = compare_openapi(BASE, candidate)
        self.assertIs(report.has_breaking_changes, False)
        self.assertEqual(report.breaking_changes, ())


class TestInputValidation(unittest.TestCase):
    def test_non_mapping_document_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi("{}", BASE)

    def test_external_ref_is_rejected(self) -> None:
        candidate = _mutate(lambda d: _users_get(d)["parameters"].append({"$ref": "other.yaml#/p"}))
        with self.assertRaises(ValueError):
            compare_openapi(BASE, candidate)


if __name__ == "__main__":
    unittest.main()
