"""Compare two OpenAPI 3.x documents and classify every change found.

Pure standard library.  :func:`compare_openapi` takes a base and a candidate
document, as returned by :func:`json.loads`, and returns an
:class:`OpenApiDiff`: sorted :class:`ApiChange` records, breaking and
non-breaking, plus the ``has_breaking_changes`` gate verdict.

What is breaking:

* a removed path, operation, request body, media type or response status code;
* a new required parameter, request body or request field, or an existing one
  that became required;
* a narrowed enum, in requests and responses alike;
* a removed response property, or one that is no longer guaranteed;
* a request type that accepts less, or a response type or enum that allows
  more, than before;
* a request object that starts to forbid additional properties, and a request
  field removed from an object that forbids them.

Everything else reported is non-breaking: new paths, operations, status codes
and media types, optional parameters and fields, response properties, relaxed
requirements, and removed parameters or request fields.

Schemas are compared recursively through ``properties``, ``items``,
``additionalProperties``, ``allOf`` and local ``$ref`` pointers; recursive
schemas are supported.  ``readOnly`` properties are ignored in requests and
``writeOnly`` ones in responses.  Outside the supported subset, and therefore
not reported, are ``oneOf``/``anyOf``/``not``, value constraints such as
``maxLength``, response headers, callbacks and security requirements.

Paths are matched by their exact key.  Changes are sorted by path, method,
location, kind and message, so the result depends only on the documents'
contents and not on their key order.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from urllib.parse import unquote

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiff", "compare_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Stands for the boolean schema ``false``, which accepts no value.
_NOTHING: Mapping = {"enum": []}


@dataclass(frozen=True)
class ApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, empty for whole-path changes.
    ``location`` names the changed element inside the operation, such as
    ``parameters.query.limit``, ``request.application/json.user.email`` or
    ``responses.200.application/json.items[].id``; it is empty when the path
    or the operation itself changed.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _lookup(document: Mapping, ref: object) -> object:
    """Return the node that the local pointer ``ref`` names."""
    if not isinstance(ref, str) or not ref.startswith("#/"):
        raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
    node: object = document
    for token in unquote(ref[2:]).split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(node, Mapping) and token in node:
            node = node[token]
        elif isinstance(node, list) and token.isdecimal() and int(token) < len(node):
            node = node[int(token)]
        else:
            raise ValueError(f"unresolved $ref {ref!r}")
    return node


def _object(document: Mapping, node: object, label: str) -> Mapping:
    """Resolve ``node`` to an object, reading a missing one as empty."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        target = _lookup(document, ref)
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        node = target
    if node is None:
        return {}
    if not isinstance(node, Mapping):
        raise ValueError(f"{label} must be an object, got {type(node).__name__}")
    return node


def _array(node: object, label: str) -> list:
    """Return ``node`` as a list, reading a missing one as empty."""
    if node is None:
        return []
    if not isinstance(node, list):
        raise ValueError(f"{label} must be an array, got {type(node).__name__}")
    return node


def _strings(node: object, label: str) -> set[str]:
    """Return the array ``node`` as a set, requiring every item to be a string."""
    items = _array(node, label)
    if not all(isinstance(item, str) for item in items):
        raise ValueError(f"{label} must contain only strings, got {items!r}")
    return set(items)


def _flatten(document: Mapping, schemas: Iterable[object]) -> list[Mapping]:
    """Expand ``$ref`` and ``allOf`` into the fragments that all apply."""
    fragments: list[Mapping] = []
    seen: set[int] = set()

    def visit(schema: object) -> None:
        if schema is True:
            return
        if schema is False:
            schema = _NOTHING
        if not isinstance(schema, Mapping):
            raise ValueError(f"schema must be an object, got {type(schema).__name__}")
        if id(schema) in seen:
            return
        seen.add(id(schema))
        if schema.keys() != {"$ref"}:  # a bare pointer adds no constraint itself
            fragments.append(schema)
        if "$ref" in schema:
            visit(_lookup(document, schema["$ref"]))
        for part in _array(schema.get("allOf"), "'allOf'"):
            visit(part)

    for schema in schemas:
        visit(schema)
    return fragments


def _intersect(sets: list[set[str]]) -> set[str] | None:
    """Intersect ``sets``; ``None`` means unconstrained."""
    return set.intersection(*sets) if sets else None


def _types(fragment: Mapping) -> set[str]:
    declared = fragment["type"]
    types = {declared} if isinstance(declared, str) else _strings(declared, "'type'")
    if fragment.get("nullable") is True:
        types.add("null")
    if "number" in types:
        types.add("integer")  # every integer is a valid number
    return types


def _canonical(values: Iterable[object]) -> set[str]:
    return {json.dumps(value, sort_keys=True, default=str) for value in values}


class _Schema:
    """The combined constraints of schemas that all apply to one value."""

    def __init__(self, document: Mapping, schemas: Iterable[object], request: bool) -> None:
        fragments = _flatten(document, schemas)
        self.key = frozenset(id(fragment) for fragment in fragments)
        self.types = _intersect([_types(f) for f in fragments if f.get("type") is not None])
        enums = [
            _canonical(_array(f["enum"], "'enum'"))
            for f in fragments
            if f.get("enum") is not None
        ]
        enums += [_canonical([f["const"]]) for f in fragments if "const" in f]
        self.enum = _intersect(enums)
        self.items = [f["items"] for f in fragments if "items" in f]
        additional = [f["additionalProperties"] for f in fragments if "additionalProperties" in f]
        self.closed = any(schema is False for schema in additional)
        self.additional = [schema for schema in additional if schema is not False]

        self.required: set[str] = set()
        properties: dict[str, list[object]] = {}
        for fragment in fragments:
            self.required.update(_strings(fragment.get("required"), "'required'"))
            declared = fragment.get("properties")
            if declared is None:
                continue
            if not isinstance(declared, Mapping):
                raise ValueError("'properties' must be an object")
            for name, schema in declared.items():
                properties.setdefault(name, []).append(schema)

        hidden_flag = "readOnly" if request else "writeOnly"
        hidden = {
            name
            for name, parts in properties.items()
            if any(f.get(hidden_flag) is True for f in _flatten(document, parts))
        }
        self.required -= hidden
        self.properties = {n: parts for n, parts in properties.items() if n not in hidden}
        if request:
            # A field may be demanded by "required" without being described.
            for name in self.required:
                self.properties.setdefault(name, [])


def _describe_types(types: set[str] | None) -> str:
    if types is None:
        return "any"
    shown = types - {"integer"} if "number" in types else types
    return "|".join(sorted(shown)) or "none"


def _describe_enum(values: set[str] | None) -> str:
    return "any value" if values is None else ", ".join(sorted(values)) or "no value"


class _Comparison:
    """Collects the changes between two documents."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []
        self.path = ""
        self.method = ""

    def add(self, kind: str, breaking: bool, message: str, location: str = "") -> None:
        self.changes.append(
            ApiChange(self.path, self.method, location, kind, breaking, message)
        )

    def objects(self, old: object, new: object, label: str) -> tuple[Mapping, Mapping]:
        return (
            _object(self.base, old, f"base {label}"),
            _object(self.candidate, new, f"candidate {label}"),
        )

    def compare_paths(self) -> None:
        old_paths, new_paths = self.objects(
            self.base.get("paths"), self.candidate.get("paths"), "'paths'"
        )
        for path in old_paths.keys() | new_paths.keys():
            if not isinstance(path, str):
                raise ValueError(f"path must be a string, got {path!r}")
            if not path.startswith("/"):
                continue  # specification extension
            self.path, self.method = path, ""
            old_item, new_item = self.objects(
                old_paths.get(path), new_paths.get(path), f"path item {path!r}"
            )
            if path not in new_paths:
                self.add("path_removed", True, f"path {path} was removed")
            elif path not in old_paths:
                self.add("path_added", False, f"path {path} was added")
            else:
                self.compare_methods(old_item, new_item)

    def compare_methods(self, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            self.method = method
            route = f"{method.upper()} {self.path}"
            old, new = self.objects(old_item.get(method), new_item.get(method), route)
            in_old = old_item.get(method) is not None
            in_new = new_item.get(method) is not None
            if in_old and in_new:
                self.compare_parameters(
                    _parameters(self.base, old_item, old),
                    _parameters(self.candidate, new_item, new),
                )
                self.compare_request_body(old.get("requestBody"), new.get("requestBody"))
                self.compare_responses(old.get("responses"), new.get("responses"))
            elif in_old:
                self.add("operation_removed", True, f"operation {route} was removed")
            elif in_new:
                self.add("operation_added", False, f"operation {route} was added")

    def compare_parameters(
        self,
        old: dict[tuple[str, str], Mapping],
        new: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in old.keys() | new.keys():
            place, name = key
            location = f"parameters.{place}.{name}"
            label = f"{place} parameter {name!r}"
            if key not in new:
                self.add("parameter_removed", False, f"{label} was removed", location)
                continue
            required = _is_required(new[key])
            if key not in old:
                word = "required" if required else "optional"
                self.add(
                    f"{word}_parameter_added", required, f"{word} {label} was added", location
                )
                continue
            if required != _is_required(old[key]):
                word = "required" if required else "optional"
                self.add(f"parameter_became_{word}", required, f"{label} became {word}", location)
            self.compare_media_schema(old[key], new[key], location, request=True)
            self.compare_content(old[key], new[key], location, request=True)

    def compare_request_body(self, old_body: object, new_body: object) -> None:
        old, new = self.objects(old_body, new_body, "request body")
        required = new.get("required") is True
        word = "required" if required else "optional"
        if old_body is None:
            if new_body is not None:
                self.add(
                    f"{word}_request_body_added", required,
                    f"{word} request body was added", "request",
                )
            return
        if new_body is None:
            self.add("request_body_removed", True, "request body was removed", "request")
            return
        if required != (old.get("required") is True):
            self.add(
                f"request_body_became_{word}", required, f"request body became {word}", "request"
            )
        self.compare_content(old, new, "request", request=True)

    def compare_responses(self, old_responses: object, new_responses: object) -> None:
        old, new = (
            {str(status): value for status, value in side.items()}
            for side in self.objects(old_responses, new_responses, "responses")
        )
        for status in old.keys() | new.keys():
            if status.startswith("x-"):
                continue
            location = f"responses.{status}"
            old_response, new_response = self.objects(
                old.get(status), new.get(status), f"response {status}"
            )
            if status not in new:
                self.add("response_removed", True, f"response {status} was removed", location)
            elif status not in old:
                self.add("response_added", False, f"response {status} was added", location)
            else:
                self.compare_content(old_response, new_response, location, request=False)

    def compare_content(
        self, old_owner: Mapping, new_owner: Mapping, location: str, *, request: bool
    ) -> None:
        old, new = self.objects(
            old_owner.get("content"), new_owner.get("content"), f"{location} content"
        )
        for media in old.keys() | new.keys():
            where = f"{location}.{media}"
            if media not in new:
                self.add("media_type_removed", True, f"media type {media} was removed", where)
            elif media not in old:
                self.add("media_type_added", False, f"media type {media} was added", where)
            else:
                old_media, new_media = self.objects(old[media], new[media], where)
                self.compare_media_schema(old_media, new_media, where, request=request)

    def compare_media_schema(
        self, old_owner: Mapping, new_owner: Mapping, location: str, *, request: bool
    ) -> None:
        self.compare_schema(
            [old_owner["schema"]] if "schema" in old_owner else [],
            [new_owner["schema"]] if "schema" in new_owner else [],
            location, request, frozenset(),
        )

    def compare_schema(
        self,
        old_schemas: list[object],
        new_schemas: list[object],
        location: str,
        request: bool,
        active: frozenset,
    ) -> None:
        """Compare two schemas, each a list of schemas that all apply.

        ``active`` holds the schema pairs being compared by the callers.  It
        ends the descent into recursive schemas, whose changes are therefore
        reported at their outermost location only.
        """
        old = _Schema(self.base, old_schemas, request)
        new = _Schema(self.candidate, new_schemas, request)
        pair = (old.key, new.key)
        if pair in active:
            return
        active = active | {pair}

        if old.types != new.types:
            narrowed = new.types is not None and (old.types is None or bool(old.types - new.types))
            widened = old.types is not None and (new.types is None or bool(new.types - old.types))
            self.add(
                "type_changed", narrowed if request else widened,
                f"type changed from {_describe_types(old.types)} to {_describe_types(new.types)}",
                location,
            )
            if old.types is not None and new.types is not None and not old.types & new.types:
                return  # unrelated types have no members worth comparing

        self.compare_enum(old.enum, new.enum, location, request)
        self.compare_properties(old, new, location, request, active)

        if new.closed and not old.closed:
            self.add(
                "additional_properties_forbidden", request,
                "additional properties are now forbidden", location,
            )
        elif not new.closed and not old.closed and (old.additional or new.additional):
            self.compare_schema(old.additional, new.additional, f"{location}.*", request, active)
        if old.items or new.items:
            self.compare_schema(old.items, new.items, f"{location}[]", request, active)

    def compare_enum(
        self, old: set[str] | None, new: set[str] | None, location: str, request: bool
    ) -> None:
        if new is not None and (old is None or old - new):
            detail = (
                f"now limited to {_describe_enum(new)}"
                if old is None
                else f"removed {_describe_enum(old - new)}"
            )
            self.add("enum_narrowed", True, f"enum narrowed: {detail}", location)
        if old is not None and (new is None or new - old):
            detail = _describe_enum(None if new is None else new - old)
            self.add("enum_widened", not request, f"enum widened: added {detail}", location)

    def compare_properties(
        self, old: _Schema, new: _Schema, location: str, request: bool, active: frozenset
    ) -> None:
        side = "request" if request else "response"
        for name in old.properties.keys() | new.properties.keys():
            where = f"{location}.{name}"
            label = f"{side} property {name!r}"
            required = name in new.required
            word = "required" if required else "optional"
            if name not in new.properties:
                self.add(
                    "property_removed", not request or new.closed, f"{label} was removed", where
                )
            elif name not in old.properties:
                self.add(
                    f"{word}_property_added", request and required,
                    f"{word} {label} was added", where,
                )
            else:
                if required != (name in old.required):
                    self.add(
                        f"property_became_{word}", required == request,
                        f"{label} became {word}", where,
                    )
                self.compare_schema(
                    old.properties[name], new.properties[name], where, request, active
                )


def _is_required(parameter: Mapping) -> bool:
    return parameter["in"] == "path" or parameter.get("required") is True


def _parameters(
    document: Mapping, item: Mapping, operation: Mapping
) -> dict[tuple[str, str], Mapping]:
    """Map ``(location, name)`` to each parameter that applies to ``operation``.

    Operation parameters override the path item's.  Header names are
    case-insensitive and therefore lower-cased.
    """
    result: dict[tuple[str, str], Mapping] = {}
    for owner in (item, operation):
        for entry in _array(owner.get("parameters"), "'parameters'"):
            parameter = _object(document, entry, "parameter")
            name, place = parameter.get("name"), parameter.get("in")
            if not isinstance(name, str) or not isinstance(place, str):
                raise ValueError(f"parameter needs string 'name' and 'in': {parameter!r}")
            result[(place, name.lower() if place == "header" else name)] = parameter
    return result


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare the OpenAPI document ``candidate`` against ``base``.

    Args:
        base: The published document.
        candidate: The proposed document.

    Returns:
        The sorted changes; ``has_breaking_changes`` is ``True`` when at least
        one of them is breaking.  Neither document is modified.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a compared part of a document is malformed, or a
            ``$ref`` is not local or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparison = _Comparison(base, candidate)
    comparison.compare_paths()
    return OpenApiDiff(
        tuple(
            sorted(
                comparison.changes,
                key=lambda c: (c.path, c.method, c.location, c.kind, c.message),
            )
        )
    )
