"""Compare two OpenAPI 3.x documents and classify each API change.

Pure standard library.  :func:`diff_openapi` compares a ``base`` and a
``candidate`` document and returns an :class:`OpenApiDiff` holding sorted
:class:`ApiChange` records and the ``has_breaking_changes`` gate verdict.

The compared subset is: paths, HTTP methods, parameters, request bodies,
response status codes, and request and response schemas (``type``, ``enum``,
``properties``, ``required`` and ``items``, at any depth).  Local ``$ref``
pointers are resolved.  Other keywords, including ``allOf``, ``anyOf``,
``oneOf`` and ``additionalProperties``, are not compared.

Breaking changes:

* a removed endpoint (path and method) or response status code;
* a parameter, request body or request field that is newly required;
* a removed response property, or a removed request or response media type;
* a narrowed ``enum`` or ``type``, including one added where there was none.

Everything else reported is non-breaking: added endpoints, status codes, media
types and optional parameters, bodies and fields; removed parameters, request
bodies and request fields; and widened ``enum`` or ``type`` constraints.

As OpenAPI specifies, ``readOnly`` properties are not part of a request and
``writeOnly`` properties are not part of a response.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiff", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_NO_SCHEMA: Mapping = {}


@dataclass(frozen=True)
class ApiChange:
    """One change between two OpenAPI documents.

    ``location`` names the changed element within the operation, for example
    ``parameter.query.limit``, ``request.body[application/json].user.name`` or
    ``response[200][application/json].items[].id``.  It is ``endpoint`` for an
    added or removed operation.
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
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(value: object, label: str) -> Mapping:
    """Return ``value`` as a mapping, treating ``None`` as empty."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _resolve(document: Mapping, node: object, label: str) -> Mapping:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            node = node[token]
    return _mapping(node, label)


def _values(schema: Mapping, key: str, label: str) -> set[str] | None:
    """Return the ``enum`` or ``type`` values as JSON text, ``None`` if absent."""
    if key not in schema:
        return None
    value = schema[key]
    if key == "type" and isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        raise ValueError(f"{label}: {key!r} must be an array")
    return {json.dumps(item, sort_keys=True, default=repr) for item in value}


def _required_names(schema: Mapping, label: str) -> set[str]:
    required = schema.get("required", [])
    if not isinstance(required, list) or not all(isinstance(n, str) for n in required):
        raise ValueError(f"{label}: 'required' must be an array of names")
    return set(required)


class _Comparison:
    """Collect the changes from ``base`` to ``candidate``."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []
        self.path = ""
        self.method = ""

    def add(self, location: str, kind: str, breaking: bool, detail: str = "") -> None:
        message = f"{self.method.upper()} {self.path}: {kind.replace('_', ' ')} at {location}"
        if detail:
            message = f"{message} ({detail})"
        self.changes.append(
            ApiChange(self.path, self.method, location, kind, breaking, message)
        )

    def constraints(self, old: Mapping, new: Mapping, location: str) -> None:
        for key in ("enum", "type"):
            before = _values(old, key, location)
            after = _values(new, key, location)
            if before == after:
                continue
            narrowed = after is not None and (before is None or not before <= after)
            detail = " -> ".join(
                "unconstrained" if values is None else f"[{', '.join(sorted(values))}]"
                for values in (before, after)
            )
            suffix = "narrowed" if narrowed else "widened"
            self.add(location, f"{key}_{suffix}", narrowed, detail)

    def schema(
        self,
        old_node: object,
        new_node: object,
        location: str,
        direction: str,
        active: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        # Every empty or missing schema shares one object, so that the cycle
        # guard also works when only one side of the comparison is recursive.
        old = _resolve(self.base, old_node, f"base {location}") or _NO_SCHEMA
        new = _resolve(self.candidate, new_node, f"candidate {location}") or _NO_SCHEMA
        # A recursive schema leads back to a pair that is already being compared.
        pair = (id(old), id(new))
        if pair in active:
            return
        active = active | {pair}
        self.constraints(old, new, location)

        old_fields, old_required = self.fields(self.base, old, location, direction)
        new_fields, new_required = self.fields(self.candidate, new, location, direction)
        names = old_fields.keys() | new_fields.keys() | old_required | new_required
        for name in sorted(names):
            child = f"{location}.{name}"
            newly_required = (
                direction == "request" and name in new_required and name not in old_required
            )
            if newly_required:
                self.add(child, "request_property_required", True)
            # Dropping a declared property removes it even if it stays required.
            if name not in new_fields and (name in old_fields or name not in new_required):
                self.add(child, f"{direction}_property_removed", direction == "response")
                continue
            if name not in old_fields and name not in old_required:
                if not newly_required:
                    kind = "required" if name in new_required else "optional"
                    self.add(child, f"{kind}_property_added", False)
                continue
            self.schema(
                old_fields.get(name), new_fields.get(name), child, direction, active
            )

        if "items" in old or "items" in new:
            self.schema(
                old.get("items"), new.get("items"), f"{location}[]", direction, active
            )

    def fields(
        self, document: Mapping, schema: Mapping, location: str, direction: str
    ) -> tuple[dict[str, object], set[str]]:
        """Return the declared properties and required names for ``direction``."""
        fields = dict(_mapping(schema.get("properties"), f"{location}: 'properties'"))
        required = _required_names(schema, location)
        hidden = "readOnly" if direction == "request" else "writeOnly"
        for name, node in list(fields.items()):
            if _resolve(document, node, f"{location}.{name}").get(hidden) is True:
                del fields[name]
                required.discard(name)
        return fields, required

    def content(
        self, old: Mapping, new: Mapping, location: str, direction: str
    ) -> None:
        old_content = _mapping(old.get("content"), f"base {location}: 'content'")
        new_content = _mapping(new.get("content"), f"candidate {location}: 'content'")
        for media in sorted(old_content.keys() | new_content.keys()):
            where = f"{location}[{media}]"
            if media not in new_content:
                self.add(where, f"{direction}_media_type_removed", True)
            elif media not in old_content:
                self.add(where, f"{direction}_media_type_added", False)
            else:
                self.schema(
                    _mapping(old_content[media], f"base {where}").get("schema"),
                    _mapping(new_content[media], f"candidate {where}").get("schema"),
                    where,
                    direction,
                )

    def parameters(
        self, document: Mapping, item: Mapping, operation: Mapping, label: str
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(in, name)`` to each effective parameter of an operation."""
        result: dict[tuple[str, str], Mapping] = {}
        for owner in (item, operation):
            declared = owner.get("parameters")
            if declared is None:
                continue
            if not isinstance(declared, list):
                raise ValueError(f"{label}: 'parameters' must be an array")
            for entry in declared:
                parameter = _resolve(document, entry, label)
                name, where = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(where, str):
                    raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
                result[(where, name)] = parameter
        return result

    def operation(
        self, old_item: Mapping, new_item: Mapping, old: Mapping, new: Mapping
    ) -> None:
        label = f"{self.method} {self.path}"
        old_parameters = self.parameters(self.base, old_item, old, f"base {label}")
        new_parameters = self.parameters(
            self.candidate, new_item, new, f"candidate {label}"
        )
        for key in sorted(old_parameters.keys() | new_parameters.keys()):
            location = f"parameter.{key[0]}.{key[1]}"
            before, after = old_parameters.get(key), new_parameters.get(key)
            if after is None:
                self.add(location, "parameter_removed", False)
                continue
            required = key[0] == "path" or after.get("required") is True
            was_required = before is not None and (
                key[0] == "path" or before.get("required") is True
            )
            if required and not was_required:
                self.add(location, "parameter_required", True)
            elif before is None:
                self.add(location, "optional_parameter_added", False)
            if before is not None:
                self.schema(before.get("schema"), after.get("schema"), location, "request")
                self.content(before, after, location, "request")

        self.request_body(old, new)
        self.responses(old, new)

    def request_body(self, old: Mapping, new: Mapping) -> None:
        location = "request.body"
        before = _resolve(self.base, old.get("requestBody"), f"base {location}")
        after = _resolve(self.candidate, new.get("requestBody"), f"candidate {location}")
        had_body = old.get("requestBody") is not None
        has_body = new.get("requestBody") is not None
        if after.get("required") is True and before.get("required") is not True:
            self.add(location, "request_body_required", True)
        elif has_body and not had_body:
            self.add(location, "optional_request_body_added", False)
        if had_body and not has_body:
            self.add(location, "request_body_removed", False)
        elif had_body:
            self.content(before, after, location, "request")

    def responses(self, old: Mapping, new: Mapping) -> None:
        # Status codes loaded from YAML may be integers, so compare them as text.
        before, after = (
            {
                str(code): response
                for code, response in _mapping(
                    operation.get("responses"), "'responses'"
                ).items()
                if not str(code).startswith("x-")
            }
            for operation in (old, new)
        )
        for code in sorted(before.keys() | after.keys()):
            location = f"response[{code}]"
            if code not in after:
                self.add(location, "response_status_removed", True)
            elif code not in before:
                self.add(location, "response_status_added", False)
            else:
                self.content(
                    _resolve(self.base, before[code], f"base {location}"),
                    _resolve(self.candidate, after[code], f"candidate {location}"),
                    location,
                    "response",
                )

    def run(self) -> None:
        old_paths = _mapping(self.base.get("paths"), "base: 'paths'")
        new_paths = _mapping(self.candidate.get("paths"), "candidate: 'paths'")
        for path in sorted(old_paths.keys() | new_paths.keys()):
            old_item = _resolve(self.base, old_paths.get(path), f"base {path}")
            new_item = _resolve(self.candidate, new_paths.get(path), f"candidate {path}")
            for method in HTTP_METHODS:
                old, new = old_item.get(method), new_item.get(method)
                self.path, self.method = path, method
                if old is None and new is None:
                    continue
                if new is None:
                    self.add("endpoint", "endpoint_removed", True)
                elif old is None:
                    self.add("endpoint", "endpoint_added", False)
                else:
                    self.operation(
                        old_item,
                        new_item,
                        _mapping(old, f"base {method} {path}"),
                        _mapping(new, f"candidate {method} {path}"),
                    )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The previous document, as a parsed mapping.
        candidate: The proposed document, as a parsed mapping.

    Returns:
        The changes sorted by path, method (in :data:`HTTP_METHODS` order),
        location and kind, with ``has_breaking_changes`` set when any change
        is breaking.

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
            key=lambda c: (c.path, HTTP_METHODS.index(c.method), c.location, c.kind),
        )
    )
    return OpenApiDiff(changes, any(change.breaking for change in changes))
