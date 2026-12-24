"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a base and a candidate
document given as dicts and returns an :class:`OpenApiDiffReport` holding one
:class:`ApiChange` per difference plus the ``has_breaking_changes`` verdict
that a CI gate can act on.

Only a subset of OpenAPI is compared, per operation (path + HTTP method):

Endpoints
    ``endpoint_removed`` is breaking, ``endpoint_added`` is not.
Parameters (path-level and operation-level, keyed by ``in`` and ``name``)
    ``parameter_removed`` is breaking.  ``parameter_added`` and
    ``required_added`` are breaking when the parameter is required;
    ``required_removed`` is not.  Path parameters always count as required.
Request body
    ``request_body_removed`` is breaking; ``request_body_added`` and
    ``required_added`` are breaking when the body is required.
Responses (keyed by status code)
    ``response_removed`` is breaking, ``response_added`` is not.
Media types under ``content``
    ``media_type_removed`` is breaking, ``media_type_added`` is not.
Schemas (parameter, request and response schemas, recursing into
``properties`` and ``items``)
    ``property_removed``, ``type_changed`` and ``enum_narrowed`` are always
    breaking; ``enum_widened`` never is.  In requests a new required property
    (``property_added`` or ``required_added``) is breaking and an optional one
    is not.  In responses ``property_added`` and ``required_added`` are safe,
    while ``required_removed`` is breaking because clients may rely on the
    property being present.

Local ``$ref`` pointers (``#/components/...``) are resolved against their own
document; recursive schemas are compared once per pair of references.

Each change carries a ``pointer``, a JSON Pointer fragment into the base
document (or the candidate for additions) such as
``#/paths/~1pets/post/requestBody/content/application~1json/schema``.
Changes are sorted by path, method, pointer and kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Operation keys of an OpenAPI path item, in the order they are compared.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``path`` and ``method`` identify the operation (``/pets``, ``get``).
    """

    kind: str
    path: str
    method: str
    pointer: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """The sorted changes found by :func:`diff_openapi`."""

    changes: tuple[ApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _list(value: object) -> list:
    return list(value) if isinstance(value, (list, tuple)) else []


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _child(pointer: str, *tokens: str) -> str:
    for token in tokens:
        pointer += "/" + token.replace("~", "~0").replace("/", "~1")
    return pointer


def _ref_of(node: object) -> str | None:
    ref = _mapping(node).get("$ref")
    return ref if isinstance(ref, str) else None


def _resolve(document: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers; unresolvable references yield ``{}``."""
    seen: set[str] = set()
    while (ref := _ref_of(node)) is not None:
        if ref in seen or not ref.startswith("#/"):
            return {}
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            node = _mapping(node).get(token.replace("~1", "/").replace("~0", "~"))
    return _mapping(node)


def _operations(document: Mapping) -> dict[tuple[str, str], tuple[Mapping, Mapping]]:
    operations = {}
    for path, raw_item in _mapping(document.get("paths")).items():
        item = _resolve(document, raw_item)
        for method in HTTP_METHODS:
            if isinstance(item.get(method), Mapping):
                operations[(str(path), method)] = (item, item[method])
    return operations


def _parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
    """Merge path-level and operation-level parameters; the latter win."""
    parameters = {}
    for raw in (*_list(item.get("parameters")), *_list(operation.get("parameters"))):
        parameter = _resolve(document, raw)
        if "in" in parameter and "name" in parameter:
            parameters[(str(parameter["in"]), str(parameter["name"]))] = parameter
    return parameters


def _parameter_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _describe(where: str, field: str) -> str:
    return f"{where} field {field!r}" if field else f"{where} schema"


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []
        self._active_refs: set[tuple[str, str]] = set()
        self._operation = ("", "")

    def add(self, kind: str, pointer: str, breaking: bool, message: str) -> None:
        path, method = self._operation
        self.changes.append(ApiChange(kind, path, method, pointer, breaking, message))

    def compare(self) -> None:
        old_operations = _operations(self.base)
        new_operations = _operations(self.candidate)
        for key in sorted(set(old_operations) | set(new_operations)):
            self._operation = key
            path, method = key
            pointer = _child("#/paths", path, method)
            label = f"{method.upper()} {path}"
            if key not in new_operations:
                self.add("endpoint_removed", pointer, True, f"{label} was removed")
            elif key not in old_operations:
                self.add("endpoint_added", pointer, False, f"{label} was added")
            else:
                (old_item, old_op), (new_item, new_op) = old_operations[key], new_operations[key]
                self.compare_parameters(old_item, old_op, new_item, new_op, pointer, label)
                self.compare_request_body(old_op, new_op, pointer, label)
                self.compare_responses(old_op, new_op, pointer, label)

    def compare_parameters(
        self, old_item: Mapping, old_op: Mapping, new_item: Mapping, new_op: Mapping, pointer: str, label: str
    ) -> None:
        old_parameters = _parameters(self.base, old_item, old_op)
        new_parameters = _parameters(self.candidate, new_item, new_op)
        for key in sorted(set(old_parameters) | set(new_parameters)):
            location, name = key
            parameter_pointer = _child(pointer, "parameters", location, name)
            where = f"{label} {location} parameter {name!r}"
            old, new = old_parameters.get(key), new_parameters.get(key)
            if new is None:
                self.add("parameter_removed", parameter_pointer, True, f"{where} was removed")
            elif old is None:
                required = _parameter_required(new)
                state = "required" if required else "optional"
                self.add("parameter_added", parameter_pointer, required, f"{where} was added as {state}")
            else:
                was, now = _parameter_required(old), _parameter_required(new)
                if now and not was:
                    self.add("required_added", parameter_pointer, True, f"{where} is now required")
                elif was and not now:
                    self.add("required_removed", parameter_pointer, False, f"{where} is no longer required")
                self.compare_schema(
                    old.get("schema"), new.get("schema"), _child(parameter_pointer, "schema"), _REQUEST, where, ""
                )

    def compare_request_body(self, old_op: Mapping, new_op: Mapping, pointer: str, label: str) -> None:
        if "requestBody" not in old_op and "requestBody" not in new_op:
            return
        body_pointer = _child(pointer, "requestBody")
        where = f"{label} request body"
        old = _resolve(self.base, old_op.get("requestBody"))
        new = _resolve(self.candidate, new_op.get("requestBody"))
        was, now = old.get("required") is True, new.get("required") is True
        if "requestBody" not in new_op:
            self.add("request_body_removed", body_pointer, True, f"{where} was removed")
        elif "requestBody" not in old_op:
            state = "required" if now else "optional"
            self.add("request_body_added", body_pointer, now, f"{where} was added as {state}")
        else:
            if now and not was:
                self.add("required_added", body_pointer, True, f"{where} is now required")
            elif was and not now:
                self.add("required_removed", body_pointer, False, f"{where} is no longer required")
            self.compare_content(old, new, body_pointer, _REQUEST, where)

    def compare_responses(self, old_op: Mapping, new_op: Mapping, pointer: str, label: str) -> None:
        old_responses = {str(code): raw for code, raw in _mapping(old_op.get("responses")).items()}
        new_responses = {str(code): raw for code, raw in _mapping(new_op.get("responses")).items()}
        for code in sorted(set(old_responses) | set(new_responses)):
            response_pointer = _child(pointer, "responses", code)
            where = f"{label} response {code}"
            if code not in new_responses:
                self.add("response_removed", response_pointer, True, f"{where} was removed")
            elif code not in old_responses:
                self.add("response_added", response_pointer, False, f"{where} was added")
            else:
                old = _resolve(self.base, old_responses[code])
                new = _resolve(self.candidate, new_responses[code])
                self.compare_content(old, new, response_pointer, _RESPONSE, where)

    def compare_content(self, old: Mapping, new: Mapping, pointer: str, direction: str, where: str) -> None:
        old_content, new_content = _mapping(old.get("content")), _mapping(new.get("content"))
        for media_type in sorted(set(old_content) | set(new_content)):
            media_pointer = _child(pointer, "content", media_type)
            media_where = f"{where} ({media_type})"
            if media_type not in new_content:
                self.add("media_type_removed", media_pointer, True, f"{media_where} was removed")
            elif media_type not in old_content:
                self.add("media_type_added", media_pointer, False, f"{media_where} was added")
            else:
                self.compare_schema(
                    _mapping(old_content[media_type]).get("schema"),
                    _mapping(new_content[media_type]).get("schema"),
                    _child(media_pointer, "schema"),
                    direction,
                    media_where,
                    "",
                )

    def compare_schema(
        self, old_raw: object, new_raw: object, pointer: str, direction: str, where: str, field: str
    ) -> None:
        refs = (_ref_of(old_raw), _ref_of(new_raw))
        if None not in refs:
            if refs in self._active_refs:
                return
            self._active_refs.add(refs)
        try:
            old, new = _resolve(self.base, old_raw), _resolve(self.candidate, new_raw)
            subject = _describe(where, field)
            if old.get("type") != new.get("type"):
                self.add(
                    "type_changed", pointer, True,
                    f"{subject} type changed from {old.get('type')!r} to {new.get('type')!r}",
                )
            self.compare_enum(old, new, pointer, subject)
            self.compare_properties(old, new, pointer, direction, where, field)
            if "items" in old and "items" in new:
                self.compare_schema(
                    old["items"], new["items"], _child(pointer, "items"), direction, where, f"{field}[]"
                )
        finally:
            self._active_refs.discard(refs)

    def compare_enum(self, old: Mapping, new: Mapping, pointer: str, subject: str) -> None:
        old_enum, new_enum = old.get("enum"), new.get("enum")
        if old_enum is None and new_enum is None:
            return
        if new_enum is None:
            self.add("enum_widened", pointer, False, f"{subject} is no longer restricted to an enum")
            return
        if old_enum is None:
            self.add("enum_narrowed", pointer, True, f"{subject} is now restricted to an enum")
            return
        old_values = {_canonical(value) for value in old_enum}
        new_values = {_canonical(value) for value in new_enum}
        if old_values - new_values:
            dropped = ", ".join(sorted(old_values - new_values))
            self.add("enum_narrowed", pointer, True, f"{subject} enum dropped {dropped}")
        if new_values - old_values:
            added = ", ".join(sorted(new_values - old_values))
            self.add("enum_widened", pointer, False, f"{subject} enum added {added}")

    def compare_properties(
        self, old: Mapping, new: Mapping, pointer: str, direction: str, where: str, field: str
    ) -> None:
        old_properties, new_properties = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required, new_required = set(_list(old.get("required"))), set(_list(new.get("required")))
        in_request = direction == _REQUEST
        for name in sorted(set(old_properties) | set(new_properties)):
            property_pointer = _child(pointer, "properties", name)
            property_field = f"{field}.{name}" if field else name
            subject = _describe(where, property_field)
            if name not in new_properties:
                self.add("property_removed", property_pointer, True, f"{subject} was removed")
            elif name not in old_properties:
                required = name in new_required
                state = "required" if required else "optional"
                self.add("property_added", property_pointer, required and in_request, f"{subject} was added as {state}")
            else:
                was, now = name in old_required, name in new_required
                if now and not was:
                    self.add("required_added", property_pointer, in_request, f"{subject} is now required")
                elif was and not now:
                    self.add("required_removed", property_pointer, not in_request, f"{subject} is no longer required")
                self.compare_schema(
                    old_properties[name], new_properties[name], property_pointer, direction, where, property_field
                )


def _check_document(document: object, label: str) -> Mapping:
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    version = document.get("openapi")
    if version is not None and not str(version).startswith("3."):
        raise ValueError(f"{label} is not an OpenAPI 3.x document (openapi: {version!r})")
    return document


def _sort_key(change: ApiChange) -> tuple:
    return (change.path, HTTP_METHODS.index(change.method), change.pointer, change.kind)


def diff_openapi(base: object, candidate: object) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The currently published OpenAPI 3.x document, as a dict.
        candidate: The proposed OpenAPI 3.x document, as a dict.

    Returns:
        A report whose ``changes`` are sorted by path, method, pointer and
        kind, and whose ``has_breaking_changes`` is ``True`` when any change
        may break existing clients.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a document declares an ``openapi`` version other than 3.x.
    """
    differ = _Differ(_check_document(base, "base"), _check_document(candidate, "candidate"))
    differ.compare()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
