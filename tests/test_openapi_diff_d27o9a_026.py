import copy
import json
import unittest

import pytest

from repo_ready.openapi_diff_d27o9a_026 import ApiChange, OpenApiDiff, compare_openapi

BODY = "requestBody[application/json]"
REPLY = "responses[200][application/json]"


def _spec(paths: object, version: str = "3.0.3", **schemas: object) -> dict:
    return {"openapi": version, "paths": paths, "components": {"schemas": schemas}}


def _operation(operation: dict, version: str = "3.0.3", **schemas: object) -> dict:
    return _spec({"/pets": {"post": operation}}, version, **schemas)


def _request(schema: object, version: str = "3.0.3", **schemas: object) -> dict:
    body = {"content": {"application/json": {"schema": schema}}}
    return _operation({"requestBody": body}, version, **schemas)


def _response(schema: object, version: str = "3.0.3", **schemas: object) -> dict:
    reply = {"description": "ok", "content": {"application/json": {"schema": schema}}}
    return _operation({"responses": {"200": reply}}, version, **schemas)


def _object(required: tuple = (), **properties: object) -> dict:
    return {"type": "object", "required": list(required), "properties": properties}


def _parameter(name: str, required: bool = False, place: str = "query", **extra: object) -> dict:
    return {"name": name, "in": place, "required": required, **extra}


def _summary(diff: OpenApiDiff) -> list[tuple[str, str, bool]]:
    return [(c.location, c.kind, c.breaking) for c in diff.changes]


STRING = {"type": "string"}
INTEGER = {"type": "integer"}


class DiffTestCase(unittest.TestCase):
    def check(self, base: dict, candidate: dict, *expected: tuple[str, str, bool]) -> None:
        """Assert the exact changes and the verdict that follows from them."""
        diff = compare_openapi(base, candidate)
        self.assertEqual(_summary(diff), list(expected))
        self.assertIs(diff.has_breaking_changes, any(breaking for _, _, breaking in expected))


class TestEndpoints(DiffTestCase):
    def test_empty_and_identical_documents(self) -> None:
        self.check(_spec({}), _spec({}))
        self.check({"openapi": "3.1.0"}, {"openapi": "3.1.0", "paths": None})
        spec = _request(_object(("a",), a=STRING))
        self.check(spec, copy.deepcopy(spec))

    def test_removed_path_is_breaking_and_added_path_is_not(self) -> None:
        diff = compare_openapi(_spec({"/a": {"get": {}}}), _spec({"/ü": {"get": {}}}))
        self.assertEqual(
            diff.changes,
            (
                ApiChange("/a", None, "", "path_removed", True, "/a: path was removed"),
                ApiChange("/ü", None, "", "path_added", False, "/ü: path was added"),
            ),
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_added_path_alone_passes_the_gate(self) -> None:
        self.check(_spec({}), _spec({"/a": {"get": {}}}), ("", "path_added", False))

    def test_removed_and_added_methods(self) -> None:
        diff = compare_openapi(
            _spec({"/a": {"get": {}, "delete": {}}}), _spec({"/a": {"get": {}, "patch": {}}})
        )
        self.assertEqual(
            diff.changes,
            (
                ApiChange("/a", "delete", "", "operation_removed", True,
                          "DELETE /a: operation was removed"),
                ApiChange("/a", "patch", "", "operation_added", False,
                          "PATCH /a: operation was added"),
            ),
        )

    def test_extensions_and_metadata_are_ignored(self) -> None:
        base = _spec({"x-owner": "a", "/a": {"summary": "s", "get": {"responses": {"x-n": 1}}}})
        self.check(base, _spec({"/a": {"get": {}}}))

    def test_path_item_reference(self) -> None:
        candidate = _spec({"/a": {"$ref": "#/components/pathItems/A", "get": {}}})
        candidate["components"]["pathItems"] = {"A": {"put": {}}}
        self.check(_spec({"/a": {"get": {}, "put": {}}}), candidate)


class TestParameters(DiffTestCase):
    def _check(self, old: list, new: list, *expected: tuple[str, str, bool]) -> None:
        self.check(_operation({"parameters": old}), _operation({"parameters": new}), *expected)

    def test_new_required_parameter_is_breaking(self) -> None:
        self._check([], [_parameter("q", True)], ("parameters[query:q]", "parameter_added", True))

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        self._check([], [_parameter("q")], ("parameters[query:q]", "parameter_added", False))

    def test_requirement_flips(self) -> None:
        location = "parameters[query:q]"
        optional, required = [_parameter("q")], [_parameter("q", True)]
        self._check(optional, required, (location, "parameter_became_required", True))
        self._check(required, optional, (location, "parameter_became_optional", False))

    def test_removed_parameter_is_not_breaking(self) -> None:
        self._check(
            [_parameter("q", True)], [], ("parameters[query:q]", "parameter_removed", False)
        )

    def test_path_parameters_are_always_required(self) -> None:
        implicit = {"name": "id", "in": "path"}
        self._check([implicit], [_parameter("id", True, "path")])
        self._check([], [implicit], ("parameters[path:id]", "parameter_added", True))

    def test_same_name_in_another_location_is_another_parameter(self) -> None:
        self._check(
            [_parameter("id")],
            [_parameter("id", True, "cookie")],
            ("parameters[cookie:id]", "parameter_added", True),
            ("parameters[query:id]", "parameter_removed", False),
        )

    def test_header_names_are_case_insensitive(self) -> None:
        self._check([_parameter("X-Id", place="header")], [_parameter("x-id", place="header")])

    def test_operation_parameters_override_path_parameters(self) -> None:
        shared = [_parameter("q", True)]
        base = _spec({"/a": {"parameters": shared, "get": {"parameters": [_parameter("q")]}}})
        candidate = _spec({"/a": {"parameters": shared, "get": {}}})
        self.check(base, candidate, ("parameters[query:q]", "parameter_became_required", True))

    def test_parameter_schema_and_content(self) -> None:
        self._check(
            [_parameter("q", schema={"enum": ["a", "b"]})],
            [_parameter("q", schema={"enum": ["a"]})],
            ("parameters[query:q]", "enum_narrowed", True),
        )
        self._check(
            [_parameter("q", content={"text/plain": {}})],
            [_parameter("q", content={"text/plain": {"schema": STRING}})],
            ("parameters[query:q][text/plain]", "type_changed", True),
        )

    def test_parameter_reference(self) -> None:
        base = _operation({"parameters": [{"$ref": "#/components/parameters/Q~1~0%20"}]})
        base["components"]["parameters"] = {"Q/~ ": _parameter("q")}
        self.check(base, _operation({"parameters": [_parameter("q")]}))


class TestRequestBody(DiffTestCase):
    def test_body_presence_and_requirement(self) -> None:
        absent = _operation({})
        optional = _operation({"requestBody": {"content": {}}})
        required = _operation({"requestBody": {"content": {}, "required": True}})
        for base, candidate, kind, breaking in (
            (absent, optional, "request_body_added", False),
            (absent, required, "request_body_added", True),
            (optional, required, "request_body_became_required", True),
            (required, optional, "request_body_became_optional", False),
            (required, absent, "request_body_removed", False),
        ):
            with self.subTest(kind=kind, breaking=breaking):
                self.check(base, candidate, ("requestBody", kind, breaking))

    def test_media_types(self) -> None:
        self.check(
            _operation({"requestBody": {"content": {"text/csv": {}}}}),
            _operation({"requestBody": {"content": {"text/plain": {}}}}),
            ("requestBody[text/csv]", "media_type_removed", True),
            ("requestBody[text/plain]", "media_type_added", False),
        )

    def test_new_required_field_is_breaking(self) -> None:
        self.check(
            _request(_object()),
            _request(_object(("name",), name=STRING)),
            (f"{BODY}.name", "property_added", True),
        )

    def test_additive_optional_field_is_not_breaking(self) -> None:
        self.check(
            _request(_object(("name",), name=STRING)),
            _request(_object(("name",), name=STRING, tag=STRING)),
            (f"{BODY}.tag", "property_added", False),
        )

    def test_field_requirement_flips(self) -> None:
        optional, required = _request(_object(a=STRING)), _request(_object(("a",), a=STRING))
        self.check(optional, required, (f"{BODY}.a", "property_became_required", True))
        self.check(required, optional, (f"{BODY}.a", "property_became_optional", False))

    def test_required_name_without_declaration(self) -> None:
        self.check(
            _request(_object()), _request(_object(("a",))), (f"{BODY}.a", "property_added", True)
        )

    def test_removed_field_breaks_only_closed_objects(self) -> None:
        base = _object(a=STRING)
        self.check(_request(base), _request(_object()), (f"{BODY}.a", "property_removed", False))
        closed = {"additionalProperties": False}
        self.check(
            _request({**base, **closed}),
            _request({**_object(), **closed}),
            (f"{BODY}.a", "property_removed", True),
        )

    def test_read_only_fields_are_ignored(self) -> None:
        hidden = {"type": "string", "readOnly": True}
        self.check(_request(_object()), _request(_object(("id",), id=hidden)))


class TestResponses(DiffTestCase):
    def test_status_codes(self) -> None:
        self.check(
            _operation({"responses": {"200": {}, "404": {}}}),
            _operation({"responses": {"200": {}, "5XX": {}, "default": {}}}),
            ("responses[404]", "response_removed", True),
            ("responses[5XX]", "response_added", False),
            ("responses[default]", "response_added", False),
        )

    def test_integer_status_codes_match_strings(self) -> None:
        self.check(_operation({"responses": {200: {}}}), _operation({"responses": {"200": {}}}))

    def test_media_type_removed(self) -> None:
        self.check(
            _response(STRING),
            _operation({"responses": {"200": {}}}),
            (REPLY, "media_type_removed", True),
        )

    def test_properties(self) -> None:
        self.check(
            _response(_object(("a", "c"), a=STRING, b=STRING, c=STRING, d=STRING)),
            _response(_object(("d", "e"), a=STRING, c=STRING, d=STRING, e=STRING)),
            (f"{REPLY}.a", "property_became_optional", True),
            (f"{REPLY}.b", "property_removed", True),
            (f"{REPLY}.c", "property_became_optional", True),
            (f"{REPLY}.d", "property_became_required", False),
            (f"{REPLY}.e", "property_added", False),
        )

    def test_write_only_fields_are_ignored(self) -> None:
        hidden = {"type": "string", "writeOnly": True}
        self.check(_response(_object(("p",), p=hidden)), _response(_object()))


class TestEnumsAndTypes(DiffTestCase):
    def test_narrowed_enum_is_breaking_everywhere(self) -> None:
        old, new = {"enum": ["a", "b"]}, {"enum": ["b"]}
        self.check(_request(old), _request(new), (BODY, "enum_narrowed", True))
        self.check(_response(old), _response(new), (REPLY, "enum_narrowed", True))

    def test_widened_enum_is_breaking_only_in_responses(self) -> None:
        old, new = {"enum": ["a"]}, {"enum": ["a", "b"]}
        self.check(_request(old), _request(new), (BODY, "enum_widened", False))
        self.check(_response(old), _response(new), (REPLY, "enum_widened", True))

    def test_enum_introduced_and_dropped(self) -> None:
        enum = {"type": "string", "enum": ["a"]}
        self.check(_request(STRING), _request(enum), (BODY, "enum_narrowed", True))
        self.check(_request(enum), _request(STRING), (BODY, "enum_widened", False))

    def test_replaced_enum_message_lists_values(self) -> None:
        diff = compare_openapi(
            _request({"enum": ["é", 1, True]}), _request({"enum": [None, True, "1"]})
        )
        self.assertEqual(
            [change.message for change in diff.changes],
            [
                f'POST /pets {BODY}: enum values removed: "é", 1',
                f'POST /pets {BODY}: enum values added: "1", null',
            ],
        )

    def test_enum_order_is_irrelevant_and_const_is_an_enum(self) -> None:
        self.check(_request({"enum": ["a", "b"]}), _request({"enum": ["b", "a"]}))
        self.check(_request({"enum": ["a"]}, "3.1.0"), _request({"const": "a"}, "3.1.0"))

    def test_large_enum(self) -> None:
        self.check(
            _request({"enum": list(range(5000))}),
            _request({"enum": list(range(4999))}),
            (BODY, "enum_narrowed", True),
        )

    def test_type_widening_depends_on_direction(self) -> None:
        number = {"type": "number"}
        self.check(_request(INTEGER), _request(number), (BODY, "type_changed", False))
        self.check(_request(number), _request(INTEGER), (BODY, "type_changed", True))
        self.check(_response(INTEGER), _response(number), (REPLY, "type_changed", True))
        self.check(_response(number), _response(INTEGER), (REPLY, "type_changed", False))

    def test_replaced_type_hides_nested_differences(self) -> None:
        diff = compare_openapi(_request(_object(a=STRING)), _request({"type": "number"}))
        self.assertEqual(
            [change.message for change in diff.changes],
            [f"POST /pets {BODY}: type changed from object to number"],
        )

    def test_nullable_matches_null_type(self) -> None:
        nullable = {"type": "string", "nullable": True}
        self.check(_request(nullable), _request({"type": ["null", "string"]}, "3.1.0"))
        self.check(_request(nullable), _request(STRING), (BODY, "type_changed", True))

    def test_missing_schema_accepts_anything(self) -> None:
        untyped = _operation({"requestBody": {"content": {"application/json": {}}}})
        diff = compare_openapi(untyped, _request(STRING))
        self.assertEqual(_summary(diff), [(BODY, "type_changed", True)])
        self.assertIn("from any to string", diff.changes[0].message)

    def test_types_are_inferred_from_structure(self) -> None:
        self.check(_request({"properties": {"a": STRING}}), _request(_object(a=STRING)))
        self.check(
            _request({"items": STRING}), _request({"type": "array", "items": STRING})
        )


class TestNestedSchemas(DiffTestCase):
    def test_nested_object_and_array_fields(self) -> None:
        def order(item: dict) -> dict:
            return _object(lines={"type": "array", "items": _object(product=item)})

        old = order(_object(sku=STRING, kind={"enum": ["a", "b"]}))
        new = order(_object(("size",), kind={"enum": ["a"]}, size=INTEGER, note=STRING))
        prefix = ".lines[].product"
        self.check(
            _request(old), _request(new),
            (f"{BODY}{prefix}.kind", "enum_narrowed", True),
            (f"{BODY}{prefix}.note", "property_added", False),
            (f"{BODY}{prefix}.size", "property_added", True),
            (f"{BODY}{prefix}.sku", "property_removed", False),
        )
        self.check(
            _response(old), _response(new),
            (f"{REPLY}{prefix}.kind", "enum_narrowed", True),
            (f"{REPLY}{prefix}.note", "property_added", False),
            (f"{REPLY}{prefix}.size", "property_added", False),
            (f"{REPLY}{prefix}.sku", "property_removed", True),
        )

    def test_additional_properties(self) -> None:
        opened, closed = {"type": "object"}, {"type": "object", "additionalProperties": False}
        restricted, relaxed = "additional_properties_restricted", "additional_properties_relaxed"
        self.check(_request(opened), _request(closed), (BODY, restricted, True))
        self.check(_request(closed), _request(opened), (BODY, relaxed, False))
        self.check(_response(opened), _response(closed), (REPLY, restricted, False))
        self.check(
            _request({"type": "object", "additionalProperties": INTEGER}),
            _request({"type": "object", "additionalProperties": STRING}),
            (f"{BODY}.*", "type_changed", True),
        )

    def test_shared_component_is_reported_at_every_use(self) -> None:
        ref = {"$ref": "#/components/schemas/Address"}
        body = _object(billing=ref, shipping=ref)
        self.check(
            _response(body, Address=_object(zip=STRING)),
            _response(body, Address=_object()),
            (f"{REPLY}.billing.zip", "property_removed", True),
            (f"{REPLY}.shipping.zip", "property_removed", True),
        )

    def test_recursive_schema_terminates(self) -> None:
        ref = {"$ref": "#/components/schemas/Node"}
        children = {"type": "array", "items": ref}
        self.check(
            _request(ref, Node=_object(children=children)),
            _request(ref, Node=_object(("id",), children=children, id=STRING)),
            (f"{BODY}.id", "property_added", True),
        )

    def test_densely_recursive_components_stay_tractable(self) -> None:
        names = [f"S{index}" for index in range(40)]
        links = {name: {"$ref": f"#/components/schemas/{name}"} for name in names}
        schemas = {name: _object(**links) for name in names}
        self.check(_response(links["S0"], **schemas), _response(links["S0"], **schemas))

    def test_all_of_is_merged(self) -> None:
        self.check(
            _request(_object(("a",), a={"type": "integer", "enum": [1]}, b=STRING)),
            _request(
                {
                    "allOf": [
                        _object(a={"type": "number"}, b=STRING),
                        {"allOf": [_object(("a",), a={"type": "integer", "enum": [1]})]},
                        {"enum": [{}, []]},
                        {"enum": [{}]},
                    ]
                }
            ),
            (BODY, "enum_narrowed", True),
        )

    def test_reference_siblings_apply_from_version_3_1(self) -> None:
        plain = {"$ref": "#/components/schemas/S"}
        extended = {**plain, "enum": ["a"]}
        self.check(_request(plain, S=STRING), _request(extended, S=STRING))
        self.check(
            _request(plain, "3.1.0", S=STRING),
            _request(extended, "3.1.0", S=STRING),
            (BODY, "enum_narrowed", True),
        )

    def test_boolean_schemas(self) -> None:
        self.check(
            _request(_object(a=True), "3.1.0"),
            _request(_object(a=False), "3.1.0"),
            (f"{BODY}.a", "enum_narrowed", True),
        )

    def test_composition_alternatives(self) -> None:
        cat, dog = ({"$ref": f"#/components/schemas/{name}"} for name in ("Cat", "Dog"))
        schemas = {"Cat": _object(a=STRING), "Dog": _object()}
        both = {"oneOf": [cat, dog]}
        swapped = {"oneOf": [dog, cat]}
        location = "<oneOf #/components/schemas/Dog>"
        self.check(_request(both, **schemas), _request(swapped, **schemas))
        for build, prefix, is_request in ((_request, BODY, True), (_response, REPLY, False)):
            with self.subTest(is_request=is_request):
                one, two = build({"oneOf": [cat]}, **schemas), build(both, **schemas)
                bare = build({}, **schemas)
                self.check(two, one, (prefix + location, "variant_removed", is_request))
                self.check(one, two, (prefix + location, "variant_added", not is_request))
                self.check(bare, one, (prefix, "composition_added", is_request))
                self.check(one, bare, (prefix, "composition_removed", not is_request))

    def test_change_inside_an_alternative(self) -> None:
        self.check(
            _request({"anyOf": [STRING, INTEGER]}),
            _request({"anyOf": [STRING, {"type": "boolean"}]}),
            (f"{BODY}<anyOf 1>", "type_changed", True),
        )


class TestReport(unittest.TestCase):
    def test_changes_are_sorted_and_independent_of_key_order(self) -> None:
        base = {"/b": {"get": {}, "trace": {}}, "/a": {"put": {}, "delete": {}}, "/c": {}}
        candidate = {"/b": {"get": {"parameters": [_parameter("z"), _parameter("a")]}}, "/a": {}}

        def flip(paths: dict) -> dict:
            return {path: dict(reversed(item.items())) for path, item in reversed(paths.items())}

        diff = compare_openapi(_spec(base), _spec(candidate))
        self.assertEqual(diff, compare_openapi(_spec(flip(base)), _spec(flip(candidate))))
        self.assertEqual(
            [(c.path, c.method, c.location) for c in diff.changes],
            [
                ("/a", "put", ""),
                ("/a", "delete", ""),
                ("/b", "get", "parameters[query:a]"),
                ("/b", "get", "parameters[query:z]"),
                ("/b", "trace", ""),
                ("/c", None, ""),
            ],
        )

    def test_to_dict_is_json_serialisable(self) -> None:
        report = compare_openapi(_spec({"/a": {}}), _spec({})).to_dict()
        self.assertEqual(
            json.loads(json.dumps(report)),
            {
                "has_breaking_changes": True,
                "changes": [
                    {
                        "path": "/a", "method": None, "location": "", "kind": "path_removed",
                        "breaking": True, "message": "/a: path was removed",
                    }
                ],
            },
        )

    def test_inputs_are_not_modified(self) -> None:
        base, candidate = _request(_object(a=STRING)), _response(_object(a=STRING))
        copies = copy.deepcopy((base, candidate))
        compare_openapi(base, candidate)
        self.assertEqual((base, candidate), copies)


class TestErrors(unittest.TestCase):
    def test_document_must_be_a_mapping(self) -> None:
        with pytest.raises(TypeError, match="base must be a mapping, got list"):
            compare_openapi([], _spec({}))
        with pytest.raises(TypeError, match="candidate must be a mapping, got NoneType"):
            compare_openapi(_spec({}), None)

    def test_version_must_be_3_x(self) -> None:
        for document in ({}, {"swagger": "2.0"}, {"openapi": "2.0"}, {"openapi": 3.0}):
            with self.subTest(document=document):
                with pytest.raises(ValueError, match="candidate: 'openapi' must be a 3.x"):
                    compare_openapi(_spec({}), document)

    def test_malformed_content(self) -> None:
        ref = "#/components/schemas/"
        cases = [
            (_spec([]), "'paths' must be an object, got list"),
            (_spec({1: {}}), "'paths' has a non-string key 1"),
            (_spec({"pets": {}}), "path 'pets' must start with '/'"),
            (_spec({"/pets": []}), "path item '/pets' must be an object"),
            (_spec({"/pets": {"post": "x"}}), "operation POST /pets must be an object"),
            (_operation({"parameters": {}}), "'parameters' must be an array"),
            (_operation({"parameters": ["q"]}), "parameter must be an object"),
            (_operation({"parameters": [{"in": "query"}]}), "parameter needs a string 'name'"),
            (_operation({"parameters": [_parameter("q", place="body")]}), "in='body'"),
            (_operation({"parameters": [_parameter("q")] * 2}), "duplicate query parameter 'q'"),
            (_operation({"parameters": [_parameter("q", "yes")]}), "'required' must be a boolean"),
            (_operation({"requestBody": []}), "'requestBody' must be an object"),
            (_operation({"requestBody": {"content": []}}), "'content' must be an object"),
            (_operation({"requestBody": {"content": {"a/b": 1}}}), "media type 'a/b' must be"),
            (_operation({"responses": []}), "'responses' must be an object"),
            (_operation({"responses": {"600": {}}}), "invalid response status code '600'"),
            (_operation({"responses": {"200": 1}}), "response 200 must be an object"),
            (_request("string"), "schema must be an object, got 'string'"),
            (_request({"type": "text"}), "unknown schema type 'text'"),
            (_request({"type": [["string"]]}), "unknown schema type"),
            (_request({"type": "string", "nullable": 1}), "'nullable' must be a boolean"),
            (_request({"enum": "a"}), "'enum' must be an array"),
            (_request({"properties": []}), "'properties' must be an object"),
            (_request({"required": "a"}), "'required' must be an array of strings"),
            (_request({"required": [1]}), "'required' must be an array of strings"),
            (_request({"allOf": {}}), "'allOf' must be an array"),
            (_request({"oneOf": {}}), "'oneOf' must be an array"),
            (_request({"$ref": "other.yaml#/A"}), "only local $ref pointers are supported"),
            (_request({"$ref": 1}), "only local $ref pointers are supported"),
            (_request({"$ref": f"{ref}Missing"}), f"unresolved $ref '{ref}Missing'"),
            (_request({"$ref": f"{ref}A"}, A={"$ref": f"{ref}A"}), f"circular $ref '{ref}A'"),
        ]
        valid = _operation(
            {
                "parameters": [_parameter("q")],
                "requestBody": {"content": {"application/json": {}, "a/b": {}}},
                "responses": {"200": {}},
            }
        )
        for document, message in cases:
            with self.subTest(message=message):
                with pytest.raises(ValueError) as caught:
                    compare_openapi(document, valid)
                self.assertTrue(str(caught.value).startswith("base: "))
                self.assertIn(message, str(caught.value))

    def test_reference_through_an_array(self) -> None:
        pointer = "#/paths/~1pets/post/parameters/{}"
        good = _operation({"parameters": [_parameter("q")]})
        good["paths"]["/a"] = {"get": {"parameters": [{"$ref": pointer.format(0)}]}}
        self.assertEqual(compare_openapi(good, good).changes, ())
        bad = copy.deepcopy(good)
        bad["paths"]["/a"]["get"]["parameters"] = [{"$ref": pointer.format(1)}]
        with pytest.raises(ValueError, match="candidate: unresolved"):
            compare_openapi(good, bad)


if __name__ == "__main__":
    unittest.main()
