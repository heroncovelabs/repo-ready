import copy
import random
import unittest

from repo_ready.openapi_diff_d25o6a_102 import (
    BREAKING_KINDS,
    NON_BREAKING_KINDS,
    ChangeRecord,
    OpenApiDiff,
    compare_openapi,
)


def _doc(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _resp(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def _kinds(diff):
    return [(c.kind, c.path, c.method, c.target) for c in diff.changes]


def _only(diff):
    """Return the single change record, failing if there is not exactly one."""
    assert len(diff.changes) == 1, diff.changes
    return diff.changes[0]


BASE = _doc(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {"200": _resp({"type": "object", "properties": {"id": {"type": "string"}}})},
            },
            "post": {
                "requestBody": _body(
                    {"type": "object", "properties": {"name": {"type": "string"}}}, required=True
                ),
                "responses": {"201": _resp({"type": "object"})},
            },
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    }
)


class TestIdentityAndVerdict(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        diff = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(diff.breaking_changes, ())

    def test_result_type_and_verdict_flag(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        diff = compare_openapi(BASE, candidate)
        self.assertIsInstance(diff, OpenApiDiff)
        self.assertIsInstance(diff.has_breaking_changes, bool)
        self.assertTrue(diff.has_breaking_changes)
        self.assertEqual(len(diff.breaking_changes), 1)

    def test_every_kind_is_classified_exactly_once(self) -> None:
        self.assertEqual(BREAKING_KINDS & NON_BREAKING_KINDS, frozenset())

    def test_non_mapping_input_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], BASE)  # type: ignore[arg-type]

    def test_record_breaking_flag_follows_kind(self) -> None:
        self.assertTrue(ChangeRecord("path_removed", "/a", "", "", "").breaking)
        self.assertFalse(ChangeRecord("path_added", "/a", "", "", "").breaking)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.path, change.breaking), ("path_removed", "/health", True))

    def test_removed_operation_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.path, change.method), ("operation_removed", "/users", "post"))
        self.assertTrue(change.breaking)

    def test_removed_query_parameter_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"] = []
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual(change.kind, "parameter_removed")
        self.assertEqual(change.target, "query:limit")
        self.assertTrue(change.breaking)

    def test_removed_response_status_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["get"]["responses"]["200"]
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.target), ("response_removed", "response:200"))
        self.assertTrue(change.breaking)

    def test_removed_response_property_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["responses"]["200"] = _resp({"type": "object", "properties": {}})
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual(change.kind, "response_property_removed")
        self.assertEqual(change.target, "response:200:application/json.id")
        self.assertTrue(change.breaking)

    def test_removed_response_media_type_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["responses"]["200"] = {"description": "ok"}
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual(change.kind, "media_type_removed")
        self.assertTrue(change.breaking)


class TestRequiredParameters(unittest.TestCase):
    def test_newly_required_query_parameter_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "page", "in": "query", "required": True, "schema": {"type": "integer"}}
        )
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.target), ("parameter_added_required", "query:page"))
        self.assertTrue(change.breaking)

    def test_new_path_parameter_is_breaking_even_without_flag(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "tenant", "in": "path"})
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual(change.kind, "parameter_added_required")
        self.assertTrue(change.breaking)

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual(change.kind, "parameter_added")
        self.assertFalse(change.breaking)

    def test_parameter_becoming_required_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual(change.kind, "parameter_became_required")
        self.assertTrue(change.breaking)

    def test_path_level_parameters_are_merged_into_operations(self) -> None:
        base = _doc({"/items/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
            "get": {"responses": {"200": {"description": "ok"}}},
        }})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/items/{id}"]["parameters"][0]["schema"] = {"type": "integer"}
        change = _only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.target), ("type_changed", "path:id"))


class TestRequiredParameterFlipIsNotHidden(unittest.TestCase):
    def test_parameter_becoming_optional_is_non_breaking(self) -> None:
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        change = _only(compare_openapi(base, BASE))
        self.assertEqual(change.kind, "parameter_became_optional")
        self.assertFalse(change.breaking)


class TestAdditiveNonBreaking(unittest.TestCase):
    def test_added_path_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/new"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(diff), [("path_added", "/new", "", "")])
        self.assertFalse(diff.has_breaking_changes)

    def test_added_operation_method_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/health"]["put"] = {"responses": {"200": {"description": "ok"}}}
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.method), ("operation_added", "put"))
        self.assertFalse(change.breaking)

    def test_added_status_code_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["responses"]["404"] = {"description": "missing"}
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.target), ("response_added", "response:404"))
        self.assertFalse(change.breaking)

    def test_added_response_property_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["responses"]["200"] = _resp({
            "type": "object",
            "properties": {"id": {"type": "string"}, "email": {"type": "string"}},
        })
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual(change.kind, "response_property_added")
        self.assertFalse(change.breaking)

    def test_added_optional_request_field_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"] = _body({
            "type": "object",
            "properties": {"name": {"type": "string"}, "nickname": {"type": "string"}},
        }, required=True)
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.target), ("request_field_added", "body:application/json.nickname"))
        self.assertFalse(change.breaking)

    def test_added_optional_media_type_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["responses"]["200"]["content"]["text/plain"] = {"schema": {"type": "string"}}
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual(change.kind, "media_type_added")
        self.assertFalse(change.breaking)

    def test_added_optional_request_body_is_non_breaking(self) -> None:
        base = copy.deepcopy(BASE)
        del base["paths"]["/users"]["post"]["requestBody"]
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = False
        change = _only(compare_openapi(base, candidate))
        self.assertEqual(change.kind, "request_body_added")
        self.assertFalse(change.breaking)


class TestNewlyRequiredRequestFields(unittest.TestCase):
    def test_new_required_request_field_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"] = _body({
            "type": "object",
            "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
            "required": ["email"],
        }, required=True)
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual(change.kind, "request_field_added_required")
        self.assertTrue(change.breaking)

    def test_request_field_becoming_required_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"] = _body({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        }, required=True)
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual(change.kind, "request_field_became_required")
        self.assertTrue(change.breaking)

    def test_request_field_becoming_optional_is_non_breaking(self) -> None:
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["post"]["requestBody"] = _body({
            "type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"],
        }, required=True)
        change = _only(compare_openapi(base, BASE))
        self.assertEqual(change.kind, "request_field_became_optional")
        self.assertFalse(change.breaking)

    def test_new_required_request_body_is_breaking(self) -> None:
        base = copy.deepcopy(BASE)
        del base["paths"]["/users"]["post"]["requestBody"]
        change = _only(compare_openapi(base, BASE))
        self.assertEqual(change.kind, "request_body_added_required")
        self.assertTrue(change.breaking)

    def test_request_body_becoming_required_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["post"]["requestBody"]["required"] = False
        change = _only(compare_openapi(base, candidate))
        self.assertEqual(change.kind, "request_body_became_required")
        self.assertTrue(change.breaking)


class TestEnumRules(unittest.TestCase):
    def _with_query_enum(self, values):
        doc = copy.deepcopy(BASE)
        doc["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"type": "integer", "enum": values}
        return doc

    def test_enum_added_to_parameter_without_one_is_breaking(self) -> None:
        candidate = self._with_query_enum([1, 2])
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.target), ("enum_added", "query:limit"))
        self.assertTrue(change.breaking)

    def test_enum_added_to_request_field_without_one_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"] = _body({
            "type": "object",
            "properties": {"name": {"type": "string", "enum": ["x"]}},
        }, required=True)
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual(change.kind, "enum_added")
        self.assertTrue(change.breaking)

    def test_request_enum_gained_value_is_non_breaking(self) -> None:
        base = self._with_query_enum([1, 2])
        candidate = self._with_query_enum([1, 2, 3])
        change = _only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.target), ("enum_widened", "query:limit"))
        self.assertFalse(change.breaking)

    def test_narrowed_request_enum_is_breaking(self) -> None:
        base = self._with_query_enum([1, 2])
        candidate = self._with_query_enum([1])
        change = _only(compare_openapi(base, candidate))
        self.assertEqual(change.kind, "enum_narrowed")
        self.assertTrue(change.breaking)

    def test_narrowed_response_enum_is_breaking(self) -> None:
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["responses"]["200"] = _resp({
            "type": "object", "properties": {"state": {"type": "string", "enum": ["on", "off"]}},
        })
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["get"]["responses"]["200"] = _resp({
            "type": "object", "properties": {"state": {"type": "string", "enum": ["on"]}},
        })
        change = _only(compare_openapi(base, candidate))
        self.assertEqual(change.kind, "enum_narrowed")
        self.assertTrue(change.breaking)

    def test_enum_removed_is_non_breaking(self) -> None:
        base = self._with_query_enum([1])
        change = _only(compare_openapi(base, BASE))
        self.assertEqual(change.kind, "enum_removed")
        self.assertFalse(change.breaking)


class TestTypeChanges(unittest.TestCase):
    def test_parameter_type_change_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"type": "string"}
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.target), ("type_changed", "query:limit"))
        self.assertTrue(change.breaking)

    def test_request_field_type_change_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"] = _body(
            {"type": "object", "properties": {"name": {"type": "integer"}}}, required=True)
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual(change.kind, "type_changed")
        self.assertTrue(change.breaking)

    def test_response_property_type_change_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["responses"]["200"] = _resp({
            "type": "object", "properties": {"id": {"type": "integer"}},
        })
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual(change.kind, "type_changed")
        self.assertTrue(change.breaking)


class TestResponseRequiredness(unittest.TestCase):
    def _base_with_required(self, required):
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["responses"]["200"] = _resp({
            "type": "object", "properties": {"id": {"type": "string"}}, "required": required,
        })
        return base

    def test_response_property_becoming_optional_is_breaking(self) -> None:
        change = _only(compare_openapi(self._base_with_required(["id"]), BASE))
        self.assertEqual(change.kind, "response_property_became_optional")
        self.assertTrue(change.breaking)

    def test_response_property_becoming_required_is_non_breaking(self) -> None:
        change = _only(compare_openapi(BASE, self._base_with_required(["id"])))
        self.assertEqual(change.kind, "response_property_became_required")
        self.assertFalse(change.breaking)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_response_field_removed_is_breaking(self) -> None:
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["responses"]["200"] = _resp({
            "type": "object",
            "properties": {"user": {"type": "object", "properties": {
                "id": {"type": "string"}, "email": {"type": "string"}}}},
        })
        candidate = copy.deepcopy(base)
        del candidate["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"][
            "properties"]["user"]["properties"]["email"]
        change = _only(compare_openapi(base, candidate))
        self.assertEqual(change.kind, "response_property_removed")
        self.assertEqual(change.target, "response:200:application/json.user.email")

    def test_nested_new_required_request_field_in_array_items_is_breaking(self) -> None:
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["post"]["requestBody"] = _body({
            "type": "object",
            "properties": {"tags": {"type": "array", "items": {"type": "object", "properties": {
                "label": {"type": "string"}}}}},
        }, required=True)
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"][
            "properties"]["tags"]["items"] = {
            "type": "object",
            "properties": {"label": {"type": "string"}, "color": {"type": "string"}},
            "required": ["color"],
        }
        change = _only(compare_openapi(base, candidate))
        self.assertEqual(change.kind, "request_field_added_required")
        self.assertEqual(change.target, "body:application/json.tags[].color")
        self.assertTrue(change.breaking)

    def test_nested_enum_narrowed_is_breaking(self) -> None:
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["post"]["requestBody"] = _body({
            "type": "object", "properties": {"address": {"type": "object", "properties": {
                "country": {"type": "string", "enum": ["US", "CA"]}}}},
        }, required=True)
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"][
            "properties"]["address"]["properties"]["country"]["enum"] = ["US"]
        change = _only(compare_openapi(base, candidate))
        self.assertEqual(change.kind, "enum_narrowed")
        self.assertEqual(change.target, "body:application/json.address.country")

    def test_local_refs_are_resolved_before_comparing(self) -> None:
        def doc(props):
            return _doc(
                {"/pets": {"get": {"responses": {"200": _resp({"$ref": "#/components/schemas/Pet"})}}}},
                components={"schemas": {"Pet": {"type": "object", "properties": props}}},
            )
        base = doc({"name": {"type": "string"}, "age": {"type": "integer"}})
        candidate = doc({"name": {"type": "string"}})
        change = _only(compare_openapi(base, candidate))
        self.assertEqual(change.kind, "response_property_removed")
        self.assertEqual(change.target, "response:200:application/json.age")

    def test_recursive_refs_terminate(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _doc(
            {"/nodes": {"get": {"responses": {"200": _resp({"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["value"] = {"type": "string"}
        change = _only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.target),
                         ("response_property_added", "response:200:application/json.value"))


class TestDeterminism(unittest.TestCase):
    def _many_changes(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"type": "string"}
        candidate["paths"]["/users"]["post"]["requestBody"] = _body(
            {"type": "object", "properties": {"name": {"type": "string"}, "x": {"type": "string"}},
             "required": ["x"]}, required=True)
        candidate["paths"]["/zeta"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        return candidate

    def test_changes_are_sorted(self) -> None:
        diff = compare_openapi(BASE, self._many_changes())
        keys = [c.sort_key() for c in diff.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertGreater(len(keys), 3)

    def test_output_ignores_key_insertion_order(self) -> None:
        base = BASE
        candidate = self._many_changes()
        expected = compare_openapi(base, candidate).changes
        rng = random.Random(7)
        for _ in range(5):
            shuffled_base = _shuffle_keys(base, rng)
            shuffled_cand = _shuffle_keys(candidate, rng)
            self.assertEqual(compare_openapi(shuffled_base, shuffled_cand).changes, expected)


def _shuffle_keys(obj, rng):
    if isinstance(obj, dict):
        items = list(obj.items())
        rng.shuffle(items)
        return {k: _shuffle_keys(v, rng) for k, v in items}
    if isinstance(obj, list):
        return [_shuffle_keys(v, rng) for v in obj]
    return obj


if __name__ == "__main__":
    unittest.main()
