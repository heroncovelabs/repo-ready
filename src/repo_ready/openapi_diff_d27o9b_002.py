"""Breaking-change comparator for an OpenAPI 3.x subset.

:func:`diff_openapi` compares two already-parsed OpenAPI documents (plain
``dict`` trees, e.g. from ``json.load``) and returns an
:class:`OpenAPIDiffReport` listing every difference as a :class:`Change`.

Compared surface:

- paths and HTTP methods (operations);
- parameters keyed by ``(in, name)``, including path-level parameters that
  apply to every operation of a path;
- request bodies (presence, ``required`` flag, media types, schemas);
- response status codes, media types and schemas;
- schemas: ``type``, ``enum``, object ``properties`` (with ``required``) and
  ``items``, recursing into nested objects and arrays.  Local ``$ref``
  pointers (``#/...``) are resolved against the document they came from;
  cyclic references terminate.

Classification (direction matters for schemas):

- Breaking: removed endpoint, newly required parameter / request body /
  request field, parameter or request body that became required, removed
  response status or media type, removed response property, response
  property that became optional, narrowed enum (value removed or enum added
  where none existed, for requests and responses alike), changed ``type``,
  changed unresolved ``$ref``.
- Non-breaking: added endpoint, parameter, status code, media type, request
  body, request field or response property; removed parameter, request body
  or request field; a parameter, request body or request field that became
  optional; a response property that became required; widened enum (value
  added or enum removed altogether).

Output is sorted by path, method, location, kind, detail and severity, so
results are deterministic.  Inputs are never modified.  Only the Python
standard library is used.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "BREAKING",
    "NON_BREAKING",
    "Change",
    "OpenAPIDiffReport",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"
_MAX_REF_HOPS = 32


@dataclass(frozen=True)
class Change:
    """One difference between base and candidate.

    ``path`` and ``method`` are empty strings when the change is not tied to
    an endpoint.  ``location`` is a dotted pointer inside the operation, such
    as ``parameters.query:limit`` or ``responses.200.content.application/json.schema``.
    """

    severity: str
    kind: str
    path: str
    method: str
    location: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {
            "severity": self.severity,
            "kind": self.kind,
            "path": self.path,
            "method": self.method,
            "location": self.location,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class OpenAPIDiffReport:
    """Sorted change records plus the breaking-change gate verdict."""

    changes: tuple[Change, ...]

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)

    @property
    def non_breaking_changes(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.severity == NON_BREAKING)

    @property
    def has_breaking_changes(self) -> bool:
        return any(c.severity == BREAKING for c in self.changes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [c.to_dict() for c in self.changes],
        }


def diff_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenAPIDiffReport:
    """Compare ``base`` with ``candidate`` and classify every difference."""
    if not isinstance(base, Mapping):
        raise TypeError("base must be a mapping (parsed OpenAPI document)")
    if not isinstance(candidate, Mapping):
        raise TypeError("candidate must be a mapping (parsed OpenAPI document)")
    comparator = _Comparator(base, candidate)
    comparator.compare_paths()
    changes = sorted(
        comparator.changes,
        key=lambda c: (c.path, c.method, c.location, c.kind, c.detail, c.severity),
    )
    return OpenAPIDiffReport(changes=tuple(changes))


def _as_map(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _resolve(node: Any, doc: Mapping[str, Any]) -> Any:
    """Follow local ``#/...`` ``$ref`` pointers; unresolvable refs are returned as-is."""
    hops = 0
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or hops >= _MAX_REF_HOPS:
            break
        target: Any = doc
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(target, Mapping) and part in target:
                target = target[part]
            else:
                return node
        node = target
        hops += 1
    return node


def _opaque_ref(node: Any) -> str | None:
    if isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        return node["$ref"]
    return None


def _fmt(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _is_required_param(param: Mapping[str, Any]) -> bool:
    return param.get("in") == "path" or bool(param.get("required", False))


class _Comparator:
    def __init__(self, base: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
        self.bdoc = base
        self.cdoc = candidate
        self.changes: list[Change] = []
        self._stack: list[tuple[int, int]] = []

    def _add(
        self,
        severity: str,
        kind: str,
        path: str,
        method: str,
        location: str,
        detail: str = "",
    ) -> None:
        self.changes.append(Change(severity, kind, path, method, location, detail))

    # ---- paths and operations -------------------------------------------------

    def compare_paths(self) -> None:
        bpaths = _as_map(self.bdoc.get("paths"))
        cpaths = _as_map(self.cdoc.get("paths"))
        for path in sorted(set(bpaths) | set(cpaths)):
            bitem = _as_map(bpaths.get(path))
            citem = _as_map(cpaths.get(path))
            bops = self._operations(bitem)
            cops = self._operations(citem)
            for method in sorted(set(bops) | set(cops)):
                if method not in cops:
                    self._add(BREAKING, "endpoint_removed", path, method, "")
                elif method not in bops:
                    self._add(NON_BREAKING, "endpoint_added", path, method, "")
                else:
                    self._compare_operation(path, method, bitem, bops[method], citem, cops[method])

    @staticmethod
    def _operations(item: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
        return {m: item[m] for m in HTTP_METHODS if isinstance(item.get(m), Mapping)}

    def _effective_params(
        self, item: Mapping[str, Any], op: Mapping[str, Any], doc: Mapping[str, Any]
    ) -> dict[tuple[str, str], Mapping[str, Any]]:
        merged: dict[tuple[str, str], Mapping[str, Any]] = {}
        for source in (item.get("parameters"), op.get("parameters")):
            if not isinstance(source, list):
                continue
            for raw in source:
                param = _resolve(raw, doc)
                if isinstance(param, Mapping) and isinstance(param.get("name"), str):
                    merged[(str(param.get("in", "")), param["name"])] = param
        return merged

    def _compare_operation(
        self,
        path: str,
        method: str,
        bitem: Mapping[str, Any],
        bop: Mapping[str, Any],
        citem: Mapping[str, Any],
        cop: Mapping[str, Any],
    ) -> None:
        self._compare_parameters(path, method, bitem, bop, citem, cop)
        self._compare_request_body(path, method, bop, cop)
        self._compare_responses(path, method, bop, cop)

    def _compare_parameters(
        self,
        path: str,
        method: str,
        bitem: Mapping[str, Any],
        bop: Mapping[str, Any],
        citem: Mapping[str, Any],
        cop: Mapping[str, Any],
    ) -> None:
        bparams = self._effective_params(bitem, bop, self.bdoc)
        cparams = self._effective_params(citem, cop, self.cdoc)
        for key in sorted(set(bparams) | set(cparams)):
            loc = f"parameters.{key[0]}:{key[1]}"
            if key not in cparams:
                self._add(NON_BREAKING, "parameter_removed", path, method, loc)
                continue
            cparam = cparams[key]
            if key not in bparams:
                if _is_required_param(cparam):
                    self._add(BREAKING, "parameter_added_required", path, method, loc)
                else:
                    self._add(NON_BREAKING, "parameter_added", path, method, loc)
                continue
            bparam = bparams[key]
            b_req = _is_required_param(bparam)
            c_req = _is_required_param(cparam)
            if c_req and not b_req:
                self._add(BREAKING, "parameter_became_required", path, method, loc)
            elif b_req and not c_req:
                self._add(NON_BREAKING, "parameter_became_optional", path, method, loc)
            self._compare_schema(
                bparam.get("schema"), cparam.get("schema"), path, method, loc + ".schema", _REQUEST
            )

    def _compare_request_body(
        self, path: str, method: str, bop: Mapping[str, Any], cop: Mapping[str, Any]
    ) -> None:
        loc = "requestBody"
        brb = _resolve(bop.get("requestBody"), self.bdoc)
        crb = _resolve(cop.get("requestBody"), self.cdoc)
        if not isinstance(brb, Mapping) and not isinstance(crb, Mapping):
            return
        if not isinstance(brb, Mapping):
            if crb.get("required", False):
                self._add(BREAKING, "request_body_added_required", path, method, loc)
            else:
                self._add(NON_BREAKING, "request_body_added", path, method, loc)
            return
        if not isinstance(crb, Mapping):
            self._add(NON_BREAKING, "request_body_removed", path, method, loc)
            return
        b_req = bool(brb.get("required", False))
        c_req = bool(crb.get("required", False))
        if c_req and not b_req:
            self._add(BREAKING, "request_body_became_required", path, method, loc)
        elif b_req and not c_req:
            self._add(NON_BREAKING, "request_body_became_optional", path, method, loc)
        self._compare_content(brb, crb, path, method, loc, _REQUEST)

    def _compare_responses(
        self, path: str, method: str, bop: Mapping[str, Any], cop: Mapping[str, Any]
    ) -> None:
        bresp = {str(k): v for k, v in _as_map(bop.get("responses")).items()}
        cresp = {str(k): v for k, v in _as_map(cop.get("responses")).items()}
        for code in sorted(set(bresp) | set(cresp)):
            loc = f"responses.{code}"
            if code not in cresp:
                self._add(BREAKING, "response_status_removed", path, method, loc)
                continue
            if code not in bresp:
                self._add(NON_BREAKING, "response_status_added", path, method, loc)
                continue
            brsp = _resolve(bresp[code], self.bdoc)
            crsp = _resolve(cresp[code], self.cdoc)
            self._compare_content(brsp, crsp, path, method, loc, _RESPONSE)

    def _compare_content(
        self,
        bowner: Any,
        cowner: Any,
        path: str,
        method: str,
        loc: str,
        direction: str,
    ) -> None:
        bcontent = _as_map(_as_map(bowner).get("content"))
        ccontent = _as_map(_as_map(cowner).get("content"))
        for mt in sorted(set(bcontent) | set(ccontent)):
            mloc = f"{loc}.content.{mt}"
            if mt not in ccontent:
                self._add(BREAKING, "media_type_removed", path, method, mloc)
                continue
            if mt not in bcontent:
                self._add(NON_BREAKING, "media_type_added", path, method, mloc)
                continue
            bmedia = _as_map(_resolve(bcontent[mt], self.bdoc))
            cmedia = _as_map(_resolve(ccontent[mt], self.cdoc))
            self._compare_schema(
                bmedia.get("schema"), cmedia.get("schema"), path, method, mloc + ".schema", direction
            )

    # ---- schemas --------------------------------------------------------------

    def _compare_schema(
        self,
        bschema: Any,
        cschema: Any,
        path: str,
        method: str,
        loc: str,
        direction: str,
    ) -> None:
        b = _resolve(bschema, self.bdoc)
        c = _resolve(cschema, self.cdoc)
        bref = _opaque_ref(b)
        cref = _opaque_ref(c)
        if bref is not None or cref is not None:
            if bref != cref:
                self._add(BREAKING, "schema_ref_changed", path, method, loc, f"{bref} -> {cref}")
            return
        b = _as_map(b)
        c = _as_map(c)
        key = (id(b), id(c))
        if key in self._stack:
            return  # cyclic reference already being compared
        self._stack.append(key)
        try:
            self._compare_type(b, c, path, method, loc)
            self._compare_enum(b, c, path, method, loc)
            self._compare_properties(b, c, path, method, loc, direction)
            if "items" in b and "items" in c:
                self._compare_schema(
                    b["items"], c["items"], path, method, loc + ".items", direction
                )
        finally:
            self._stack.pop()

    def _compare_type(
        self, b: Mapping[str, Any], c: Mapping[str, Any], path: str, method: str, loc: str
    ) -> None:
        if "type" in b and "type" in c and b["type"] != c["type"]:
            self._add(
                BREAKING,
                "type_changed",
                path,
                method,
                loc,
                f"{_fmt(b['type'])} -> {_fmt(c['type'])}",
            )

    def _compare_enum(
        self, b: Mapping[str, Any], c: Mapping[str, Any], path: str, method: str, loc: str
    ) -> None:
        benum = b.get("enum")
        cenum = c.get("enum")
        if not isinstance(benum, list) and not isinstance(cenum, list):
            return
        if not isinstance(cenum, list):
            self._add(NON_BREAKING, "enum_removed", path, method, loc)
            return
        if not isinstance(benum, list):
            self._add(BREAKING, "enum_narrowed", path, method, loc, f"enum added {_fmt(cenum)}")
            return
        removed = [v for v in benum if v not in cenum]
        added = [v for v in cenum if v not in benum]
        if removed:
            self._add(BREAKING, "enum_narrowed", path, method, loc, f"removed {_fmt(removed)}")
        if added:
            self._add(NON_BREAKING, "enum_widened", path, method, loc, f"added {_fmt(added)}")

    def _compare_properties(
        self,
        b: Mapping[str, Any],
        c: Mapping[str, Any],
        path: str,
        method: str,
        loc: str,
        direction: str,
    ) -> None:
        bprops = _as_map(b.get("properties"))
        cprops = _as_map(c.get("properties"))
        breq = set(b.get("required") or []) if isinstance(b.get("required"), list) else set()
        creq = set(c.get("required") or []) if isinstance(c.get("required"), list) else set()
        is_request = direction == _REQUEST
        for name in sorted(set(bprops) | set(cprops)):
            ploc = f"{loc}.properties.{name}"
            if name not in cprops:
                if is_request:
                    self._add(NON_BREAKING, "request_field_removed", path, method, ploc)
                else:
                    self._add(BREAKING, "response_property_removed", path, method, ploc)
                continue
            if name not in bprops:
                if is_request:
                    if name in creq:
                        self._add(BREAKING, "request_field_added_required", path, method, ploc)
                    else:
                        self._add(NON_BREAKING, "request_field_added", path, method, ploc)
                else:
                    self._add(NON_BREAKING, "response_property_added", path, method, ploc)
                continue
            was_req = name in breq
            is_req = name in creq
            if is_req and not was_req:
                if is_request:
                    self._add(BREAKING, "request_field_became_required", path, method, ploc)
                else:
                    self._add(NON_BREAKING, "response_property_became_required", path, method, ploc)
            elif was_req and not is_req:
                if is_request:
                    self._add(NON_BREAKING, "request_field_became_optional", path, method, ploc)
                else:
                    self._add(BREAKING, "response_property_became_optional", path, method, ploc)
            self._compare_schema(bprops[name], cprops[name], path, method, ploc, direction)
