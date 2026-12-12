"""The .rosev container, version 0.

Layout (little endian): magic "ROSV" | u16 version | u32 body length |
32-byte SHA-256 of body | body (UTF-8 JSON program).

Backends turn a program into source text, so everything is validated on load.
The hash detects corruption; it is not a signature.
"""
import hashlib
import json
import math
import struct

HEADER = struct.Struct("<4sHI32s")
VERSION = 0
# op -> operand register types ("param", "const", "load", "store" are special)
SIGNATURES = {"add": "ff", "sub": "ff", "mul": "ff", "div": "ff", "neg": "f",
              "lt": "ff", "gt": "ff", "select": "bff"}


def _require(ok, why):
    if not ok:
        raise ValueError(f"invalid ROSe V program: {why}")


def validate(p):
    _require(isinstance(p["name"], str) and p["name"].isascii() and p["name"].isidentifier(), "name")
    stride, params, types = p["stride"], p["params"], p["types"]
    _require(type(stride) is int and 0 < stride <= 1024, "stride")
    _require(all(isinstance(n, str) and n.isidentifier() for n in params), "params")
    _require(isinstance(types, str) and set(types) <= {"f", "b"}, "types")
    defined = 0
    def index(value, limit):
        _require(type(value) is int and 0 <= value < limit, "index out of range")
    for op, *a in p["code"]:
        if op == "store":
            _require(len(a) == 2, "store arity")
            index(a[0], stride)
            index(a[1], defined)
            _require(types[a[1]] == "f", "store type")
            continue
        _require(a and a[0] == defined and defined < len(types), "registers must be defined in order")
        result, args = types[defined], a[1:]
        _require(result == ("b" if op in ("lt", "gt") else "f"), "result type")
        if op in ("param", "load"):
            _require(len(args) == 1, "arity")
            index(args[0], len(params) if op == "param" else stride)
        elif op == "const":
            _require(len(args) == 1 and type(args[0]) is float and math.isfinite(args[0])
                     and abs(args[0]) <= 3.4e38, "const")
        else:
            _require(op in SIGNATURES and len(args) == len(SIGNATURES[op]), f"op {op!r}")
            for reg, kind in zip(args, SIGNATURES[op]):
                index(reg, defined)
                _require(types[reg] == kind, "operand type")
        defined += 1
    return p


def pack(program):
    body = json.dumps(validate(program), separators=(",", ":")).encode()
    return HEADER.pack(b"ROSV", VERSION, len(body), hashlib.sha256(body).digest()) + body


def unpack(blob):
    _require(len(blob) >= HEADER.size, "truncated")
    magic, version, length, digest = HEADER.unpack_from(blob)
    body = blob[HEADER.size:]
    _require(magic == b"ROSV" and version == VERSION, "magic or version")
    _require(len(body) == length and hashlib.sha256(body).digest() == digest, "corrupt body")
    return validate(json.loads(body))
