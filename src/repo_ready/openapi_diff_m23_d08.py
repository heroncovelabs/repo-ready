"""Compare a subset of two OpenAPI 3.x documents and classify API changes.

Pure standard library.  :func:`compare_openapi_specs` takes a ``base`` and a
``candidate`` document (parsed mappings) and returns a
:class:`OpenApiDiffReport` of :class:`ApiChange` records.

Breaking changes
    ``endpoint_removed`` (one per removed path and method),
    ``parameter_required`` (new or newly required), ``parameter_removed``,
    ``request_body_required``, ``request_body_removed``,
    ``request_field_required``, ``request_field_removed``,
    ``response_status_removed``, ``response_property_removed``,
    ``media_type_removed``, ``enum_narrowed`` (values removed, or an ``enum``
    newly imposed), ``enum_widened`` in a response, an incompatible
    ``type_changed``, ``schema_closed`` in a request and ``schema_opened`` in a
    response.

Non-breaking changes
    ``endpoint_added``, ``parameter_added``, ``request_body_added``,
    ``request_field_added``, ``response_status_added``,
    ``response_property_added``, ``media_type_added``, ``enum_widened`` in a
    request, a compatible ``type_changed``, ``schema_closed`` in a response and
    ``schema_opened`` in a request.

Schemas are compared recursively through ``properties``, ``items`` and
``additionalProperties``; an absent ``items`` or ``additionalProperties``
allows any value and ``false`` allows none.  Composition keywords (``allOf``, ``anyOf``,
``oneOf``, ``not``) are not compared.  ``readOnly`` properties are not part of
requests and ``writeOnly`` properties are not part of responses.  Local
``$ref`` pointers are resolved and recursive schemas are supported.

Changes are sorted by path, method in :data:`HTTP_METHODS` order, location,
kind and message, so the result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiffReport",
    "compare_openapi_specs",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: The schema that allows any value.
_ANY: Mapping = {}


@dataclass(frozen=True)
class ApiChange:
    """One change between two documents.

    ``location`` is ``""`` for a whole endpoint, otherwise a dotted position
    such as ``request.query.limit`` or ``response.200[application/json].id``.
    """

    kind: str
    path: str
    method: str
    location: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """The sorted changes and the gate verdict."""

    changes: tuple[ApiChange, ...]
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(node: object, what: str) -> Mapping:
    """Return ``node`` as a mapping, treating ``None`` as empty."""
    if node is None:
        return {}
    if not isinstance(node, Mapping):
        raise ValueError(f"{what} must be an object, got {type(node).__name__}")
    return node


def _array(node: object, what: str) -> list:
    if node is None:
        return []
    if not isinstance(node, list):
        raise ValueError(f"{what} must be an array, got {type(node).__name__}")
    return node


def _resolve(document: Mapping, node: object, what: str) -> Mapping:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{what}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{what}: circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"{what}: unresolved $ref {ref!r}")
            node = node[token]
    return _mapping(node, what)


def _schema(document: Mapping, node: object, what: str) -> Mapping:
    # OpenAPI 3.1 allows boolean schemas, which declare nothing to compare.
    if isinstance(node, bool):
        return _ANY
    return _resolve(document, node, what)


def _types(schema: Mapping) -> frozenset[str]:
    """Return the declared types; an empty set means any type."""
    declared = schema.get("type")
    if declared is None:
        return frozenset()
    types = {str(item) for item in (declared if isinstance(declared, list) else [declared])}
    if schema.get("nullable") is True:
        types.add("null")
    return frozenset(types)


def _accepts(wide: frozenset[str], narrow: frozenset[str]) -> bool:
    """Whether every value of types ``narrow`` is also of types ``wide``."""
    if not wide:
        return True
    if not narrow:
        return False
    return all(t in wide or (t == "integer" and "number" in wide) for t in narrow)


def _enum(schema: Mapping, what: str) -> dict[str, object] | None:
    if "enum" not in schema:
        return None
    values = _array(schema["enum"], f"{what} enum")
    # Keyed by JSON text so that 1 and true differ and objects are comparable.
    return {json.dumps(value, sort_keys=True, default=repr): value for value in values}


class _Comparison:
    """Collect the changes between two documents."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []
        self.path = ""
        self.method = ""

    def add(self, kind: str, location: str, breaking: bool, detail: str) -> None:
        subject = f"{self.method.upper()} {self.path}"
        if location:
            subject = f"{subject} {location}"
        self.changes.append(
            ApiChange(kind, self.path, self.method, location, breaking, f"{subject}: {detail}")
        )

    def run(self) -> None:
        old_paths = self._endpoints(self.base, "base")
        new_paths = self._endpoints(self.candidate, "candidate")
        for path in sorted(old_paths.keys() | new_paths.keys()):
            old_item = old_paths.get(path, {})
            new_item = new_paths.get(path, {})
            for method in HTTP_METHODS:
                old = old_item.get(method)
                new = new_item.get(method)
                self.path, self.method = path, method
                if old is None and new is None:
                    continue
                if new is None:
                    self.add("endpoint_removed", "", True, "endpoint was removed")
                elif old is None:
                    self.add("endpoint_added", "", False, "endpoint was added")
                else:
                    old = _mapping(old, f"base {method} {path}")
                    new = _mapping(new, f"candidate {method} {path}")
                    self._parameters(old_item, old, new_item, new)
                    self._request_body(old, new)
                    self._responses(old, new)

    def _endpoints(self, document: Mapping, label: str) -> dict[str, Mapping]:
        paths = _mapping(document.get("paths"), f"{label} 'paths'")
        return {
            str(path): _resolve(document, item, f"{label} path {path}")
            for path, item in paths.items()
            if not str(path).startswith("x-")
        }

    def _parameter_map(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], tuple[str, Mapping]]:
        """Map ``(in, name)`` to the name and definition of each parameter."""
        what = f"{self.method} {self.path} parameter"
        result: dict[tuple[str, str], tuple[str, Mapping]] = {}
        # Operation parameters override path-level ones.
        for owner in (item, operation):
            for entry in _array(owner.get("parameters"), f"{what}s"):
                parameter = _resolve(document, entry, what)
                name, where = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(where, str):
                    raise ValueError(f"{what} needs string 'name' and 'in'")
                # HTTP header names are case-insensitive.
                key = name.lower() if where == "header" else name
                result[(where, key)] = (name, parameter)
        return result

    def _parameters(
        self, old_item: Mapping, old: Mapping, new_item: Mapping, new: Mapping
    ) -> None:
        before = self._parameter_map(self.base, old_item, old)
        after = self._parameter_map(self.candidate, new_item, new)
        for key in sorted(before.keys() | after.keys()):
            where = key[0]
            name, parameter = after[key] if key in after else before[key]
            location = f"request.{where}.{name}"
            if key not in after:
                self.add("parameter_removed", location, True, "parameter was removed")
                continue
            required = where == "path" or parameter.get("required") is True
            previous = before[key][1] if key in before else None
            was_required = previous is not None and (
                where == "path" or previous.get("required") is True
            )
            if required and not was_required:
                self.add("parameter_required", location, True, "parameter is now required")
            elif previous is None:
                self.add("parameter_added", location, False, "optional parameter was added")
            if previous is not None:
                self._compare(
                    previous.get("schema", {}), parameter.get("schema", {}),
                    location, "request", set(),
                )

    def _request_body(self, old: Mapping, new: Mapping) -> None:
        what = f"{self.method} {self.path} requestBody"
        before = _resolve(self.base, old.get("requestBody"), what)
        after = _resolve(self.candidate, new.get("requestBody"), what)
        location = "request.body"
        if after.get("required") is True and before.get("required") is not True:
            self.add("request_body_required", location, True, "request body is now required")
        elif after and not before:
            self.add("request_body_added", location, False, "optional request body was added")
        if before and not after:
            self.add("request_body_removed", location, True, "request body was removed")
        elif before:
            self._content(before, after, location, "request")

    def _responses(self, old: Mapping, new: Mapping) -> None:
        what = f"{self.method} {self.path} responses"
        before, after = (
            {
                str(status): response
                for status, response in _mapping(operation.get("responses"), what).items()
                if not str(status).startswith("x-")
            }
            for operation in (old, new)
        )
        for status in sorted(before.keys() | after.keys()):
            location = f"response.{status}"
            if status not in after:
                self.add("response_status_removed", location, True, "status code was removed")
            elif status not in before:
                self.add("response_status_added", location, False, "status code was added")
            else:
                self._content(
                    _resolve(self.base, before[status], what),
                    _resolve(self.candidate, after[status], what),
                    location,
                    "response",
                )

    def _content(self, old: Mapping, new: Mapping, location: str, direction: str) -> None:
        what = f"{self.method} {self.path} {location} content"
        before = _mapping(old.get("content"), what)
        after = _mapping(new.get("content"), what)
        for media in sorted(before.keys() | after.keys()):
            here = f"{location}[{media}]"
            if media not in after:
                self.add("media_type_removed", here, True, "media type was removed")
            elif media not in before:
                self.add("media_type_added", here, False, "media type was added")
            else:
                self._compare(
                    _mapping(before[media], what).get("schema", {}),
                    _mapping(after[media], what).get("schema", {}),
                    here,
                    direction,
                    set(),
                )

    def _properties(
        self, document: Mapping, schema: Mapping, direction: str, what: str
    ) -> tuple[dict[str, Mapping], set[str]]:
        """Return the properties and required names visible in ``direction``."""
        hidden_flag = "readOnly" if direction == "request" else "writeOnly"
        properties: dict[str, Mapping] = {}
        hidden: set[str] = set()
        for name, node in _mapping(schema.get("properties"), f"{what} properties").items():
            resolved = _schema(document, node, what)
            if resolved.get(hidden_flag) is True:
                hidden.add(name)
            else:
                properties[name] = resolved
        required = set(_array(schema.get("required"), f"{what} required"))
        return properties, required - hidden

    def _compare(
        self,
        old: object,
        new: object,
        location: str,
        direction: str,
        active: set[tuple[int, int]],
    ) -> None:
        what = f"{self.method} {self.path} {location}"
        before = _schema(self.base, old, what)
        after = _schema(self.candidate, new, what)
        # A pair already being compared means the schema refers back to itself.
        pair = (id(before), id(after))
        if pair in active:
            return
        active.add(pair)

        self._compare_values(before, after, location, direction, what)

        old_props, old_required = self._properties(self.base, before, direction, what)
        new_props, new_required = self._properties(self.candidate, after, direction, what)
        if direction == "request":
            for name in sorted(new_required - old_required):
                self.add(
                    "request_field_required", f"{location}.{name}", True,
                    "field is now required",
                )
        for name in sorted(old_props.keys() | new_props.keys()):
            here = f"{location}.{name}"
            if name not in new_props:
                self.add(
                    f"{direction}_{'field' if direction == 'request' else 'property'}_removed",
                    here, True, "field was removed",
                )
            elif name not in old_props:
                if direction == "response":
                    self.add("response_property_added", here, False, "property was added")
                elif name not in new_required:
                    self.add("request_field_added", here, False, "optional field was added")
            else:
                self._compare(old_props[name], new_props[name], here, direction, active)

        for keyword, suffix in (("items", "[]"), ("additionalProperties", ".*")):
            if keyword in before or keyword in after:
                self._compare_subschema(
                    before.get(keyword), after.get(keyword),
                    location + suffix, direction, active,
                )
        active.discard(pair)

    def _compare_subschema(
        self,
        old: object,
        new: object,
        location: str,
        direction: str,
        active: set[tuple[int, int]],
    ) -> None:
        """Compare ``items`` or ``additionalProperties``.

        An absent keyword allows any value and ``false`` allows none.
        """
        if old is False or new is False:
            if old is not new:
                closed = new is False
                # Closing rejects old requests; opening permits new responses.
                self.add(
                    "schema_closed" if closed else "schema_opened",
                    location,
                    closed == (direction == "request"),
                    "values are no longer allowed" if closed else "values are now allowed",
                )
            return
        # One shared object for "any value" keeps the recursion guard effective.
        self._compare(
            _ANY if old is None or old is True else old,
            _ANY if new is None or new is True else new,
            location, direction, active,
        )

    def _compare_values(
        self, before: Mapping, after: Mapping, location: str, direction: str, what: str
    ) -> None:
        """Compare the ``type`` and ``enum`` of one schema."""
        old_types, new_types = _types(before), _types(after)
        if old_types != new_types:
            # Requests must keep accepting old values; responses must not emit new ones.
            compatible = (
                _accepts(new_types, old_types)
                if direction == "request"
                else _accepts(old_types, new_types)
            )
            self.add(
                "type_changed", location, not compatible,
                f"type changed from {sorted(old_types)} to {sorted(new_types)}",
            )
        old_enum, new_enum = _enum(before, what), _enum(after, what)
        # A wider enum in a response sends clients values they never handled.
        widening_breaks = direction == "response"
        if old_enum is None:
            if new_enum is not None:
                self.add("enum_narrowed", location, True, "enum restriction was added")
        elif new_enum is None:
            self.add("enum_widened", location, widening_breaks, "enum restriction was removed")
        else:
            removed = sorted(old_enum.keys() - new_enum.keys())
            added = sorted(new_enum.keys() - old_enum.keys())
            if removed:
                self.add(
                    "enum_narrowed", location, True,
                    f"enum values removed: {', '.join(removed)}",
                )
            if added:
                self.add(
                    "enum_widened", location, widening_breaks,
                    f"enum values added: {', '.join(added)}",
                )


def compare_openapi_specs(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Compare OpenAPI 3.x document ``base`` with ``candidate``.

    Args:
        base: The previous document, as a parsed mapping.
        candidate: The proposed document, as a parsed mapping.

    Returns:
        The sorted changes and whether any of them is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a compared part of a document is malformed, or a
            ``$ref`` is not local, is circular or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparison = _Comparison(base, candidate)
    comparison.run()
    changes = tuple(
        sorted(
            comparison.changes,
            key=lambda c: (
                c.path, HTTP_METHODS.index(c.method), c.location, c.kind, c.message
            ),
        )
    )
    return OpenApiDiffReport(changes, any(change.breaking for change in changes))
